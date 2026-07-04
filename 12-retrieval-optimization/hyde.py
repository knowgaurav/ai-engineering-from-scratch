"""--live generates the hypothetical passage. The default exposes a fixed rewrite."""

import argparse
import os

from fastembed import TextEmbedding

QUERY = "How do liquid trees help with dirty air in cities?"
HYPOTHESIS = (
    "Street-level photobioreactors circulate air through microalgae in water. "
    "Algae consume carbon dioxide during photosynthesis."
)
CORPUS = {
    "algae": "A microalgal photobioreactor captures carbon dioxide via photosynthesis.",
    "parks": "Urban trees improve air quality and offer shade on city streets.",
    "irrigation": "Liquid fertilizers are used for young trees in dry soil.",
    "water": "Municipal water purification uses filters and settling tanks.",
}


def compare(model, hypothesis):
    query, rewrite, *docs = model.embed([QUERY, hypothesis, *CORPUS.values()])
    for name, vector in [("Original", query), ("HyDE", rewrite)]:
        ranked = sorted(
            ((float(vector @ d), key) for key, d in zip(CORPUS, docs)), reverse=True
        )
        print(name, [(key, round(score, 3)) for score, key in ranked])
        print("Retrieved source:", CORPUS[ranked[0][1]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    hypoth = HYPOTHESIS
    if ap.parse_args().live:
        from google import genai

        with genai.Client(api_key=os.environ["GEMINI_API_KEY"]) as client:
            hypoth = client.models.generate_content(
                model=os.environ["GEMINI_MODEL"],
                contents="Draft a short technical passage for retrieval about: " + QUERY,
            ).text
            if not hypoth:
                raise ValueError("Empty rewrite")
    print("Search key only:", hypoth)
    compare(TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", threads=2), hypoth)
