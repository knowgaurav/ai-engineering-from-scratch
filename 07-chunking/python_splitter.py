"""Trace LangChain Python chunks to source lines."""

from pathlib import Path
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

source = (
    Path(__file__).resolve().parents[1] / "sample_repo" / "billing.py"
).read_text()
for size in [128, 512]:
    splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON,
        chunk_size=size,
        chunk_overlap=20,
        add_start_index=True,
    )
    chunks = splitter.create_documents([source], metadatas=[{"file": "billing.py"}])
    print("Size", size, "chunks", len(chunks))
    for chunk in chunks:
        start = chunk.metadata["start_index"]
        assert start >= 0 and source[start:].startswith(chunk.page_content)
        if "def is_within_quota" in chunk.page_content:
            line = source.count("\n", 0, start) + 1
            print(
                chunk.metadata["file"],
                line,
                "has decorator",
                "@staticmethod" in chunk.page_content,
                "has body",
                "return 0 <=" in chunk.page_content,
            )
