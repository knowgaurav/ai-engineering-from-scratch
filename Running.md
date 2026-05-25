# Running the examples

[Home](README.md) · [Browse Python in Obsidian](Python.md)

Run commands from the project root. The examples were verified with Python 3.12.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python 01-llms/variance.py
python 02-prompting/prompt_trials.py
python 03-structured-output/fact_checker.py
```

Fixed example data is separate from fresh model calls. Rerunning with another model, corpus or seed can change results. Local demonstrations use small fixtures so you can inspect failures without paying for API calls.

For any chapter, run `python` followed by the linked script path from the project root. In Chapter 26, run `client.py` or `adapter.py` to start `server.py` automatically. Running the server alone leaves it waiting for requests. Use the Python reader to inspect the programs without installing anything.

## LangChain and LangGraph

Use the sixth example in each chapter to follow the frameworks. Keep the folders together. Several scripts reuse the [chat model](Python.md#01-06), [code retriever](Python.md#06-06) and [MCP catalog](Python.md#25-06).

```sh
python 19-agents/tool_graph.py
python 06-rag/retriever_agent.py
python 17-short-term-memory/summary_agent.py
python 18-long-term-memory/rules_agent.py
python 22-human-approval/approval_agent.py
python 26-mcp-integrations/mcp_agent.py
python 27-skills/coding_agent.py
python 27-skills/coding_agent.py --reject
python 27-skills/coding_agent.py --mismatch
```

The default chat model replays explicit decisions. The tools, local embeddings, graph transitions, middleware, SQLite checkpoints and MCP subprocess run locally. A successful replay checks the control flow. It cannot tell you how well a hosted model will choose tools.

Compare the last three runs. The sample writes the verified limit of 10 to a temporary file, skips the rejected write, then refuses an approved value of 11 because the evidence disagrees. Each run cleans up its temporary directory.

## Local models

```sh
python 06-rag/retrieve.py
python 07-chunking/syntax_tree.py
python 08-vector-search/chroma_store.py
python 08-vector-search/qdrant_filter.py
python 10-hybrid-search/hybrid_pipeline.py
python 11-rag-architectures/tree_rag.py
python 12-retrieval-optimization/route_query.py
python 12-retrieval-optimization/hyde.py
python 12-retrieval-optimization/cache_sweep.py
python 14-rag-evaluation/compare_runs.py
python 17-short-term-memory/checkpoints.py
python 18-long-term-memory/namespaces.py
python 21-durable-agents/task_plan.py
python 22-human-approval/graph_interrupt.py
python 25-mcp/discovery.py
python 26-mcp-integrations/client.py
python 26-mcp-integrations/adapter.py
python 26-mcp-integrations/browser_budget.py
python 27-skills/skills.py
python 27-skills/code_harness.py
python 27-skills/portfolio.py
```

FastEmbed downloads MiniLM model weights on first use, about 200 MB for the encoder and reranker combined. Later calls reuse the local cache. Codebase retrieval, evaluation and MCP examples run against the shared 4-file fixture in `sample_repo/`. A reranker may output negative logits. A probability threshold from a different model will have a different meaning.

[Chroma persistence](Python.md#08-04) opens a real collection twice inside a temporary directory. The [browser budget](Python.md#26-05) runs LangChain middleware against a scripted model and local page responses. Compare the two stop messages with the successful third run.

### What to check in the portfolio example

[Follow the portfolio build](27-skills/Portfolio.md). The harness uses an in-memory Qdrant collection for hybrid queries and a JSON simulation of the Chroma branch. The portfolio script uses its own Python ranking baseline. It creates a temporary copy of the four files and cleans up on exit. Look for `recover: ['page']`, four distinct usage receipts and one refreshed chunk. The order of independent worker messages can vary.

`sample_repo/` is a retrieval fixture. Its login code uses dummy values and provides no real authentication. Keep real data and credentials out of it.

## Optional cloud experiments

### LangChain

Set `OPENAI_API_KEY` and `OPENAI_MODEL` outside the vault. Choose a model that supports tool calling and temperature zero. Only use `--live` when you intend to send the prompt and any tool results to the provider. Calls can incur charges. The retrieval and coding examples can send contents of `sample_repo/`. Keep those files synthetic.

```sh
python 04-function-calling/tool_agent.py --live
python 19-agents/tool_graph.py --live
```

The first command runs a tool loop. The second runs two separate implementations. The [chat model](Python.md#01-06), [structured output](Python.md#03-06), [retriever](Python.md#06-06), [MCP agent](Python.md#26-06) and [coding assistant](Python.md#27-06) also accept `--live`. The live coding assistant asks before writing the temporary note.

### Gemini

Set `GEMINI_API_KEY` and `GEMINI_MODEL` in your shell using your own credentials and an available model ID. Keep keys outside the vault. The `--live` switch sends the example prompts to Gemini and can incur charges. Start with a small call count.

```sh
python 01-llms/variance.py --live --runs 2
python 02-prompting/prompt_trials.py --live --runs 1
python 04-function-calling/calibration.py --live --limit 3
```

The three commands request four, fifteen and six generations respectively before any SDK retries. Use the default offline examples if you only want to inspect the sample comparisons.

## Obsidian

Use **Open folder as vault** and select `ai-engineering-from-scratch`. Open the root README, then follow the chapter links. Search for chapter titles or aliases like BM25. Choose any of the six topic titles to read its code without a plugin. The link below each example returns to its chapter.
