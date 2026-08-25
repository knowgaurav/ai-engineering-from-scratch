---
aliases: ["Visual review", "AI Engineering diagrams"]
tags: [ai/review]
---

# Visual review

[Chapters](README.md) · [Interview questions](Review.md) · [Code reader](Python.md)

Pick a chapter or project. Read the diagram, answer the question aloud, then tap the question to check. Expand **Six examples** to follow the numbered Python examples in order.

- **LLMs and prompting** · [01](#Chapter%2001%20%C2%B7%20Understanding%20LLMs) · [02](#Chapter%2002%20%C2%B7%20Prompt%20Engineering) · [03](#Chapter%2003%20%C2%B7%20Structured%20Outputs%20and%20Reliability)
- **Tools** · [04](#Chapter%2004%20%C2%B7%20Function%20Calling) · [05](#Chapter%2005%20%C2%B7%20Advanced%20Tool%20Calling)
- **Retrieval** · [06](#Chapter%2006%20%C2%B7%20RAG%20Fundamentals) · [07](#Chapter%2007%20%C2%B7%20Chunking%20Strategies) · [08](#Chapter%2008%20%C2%B7%20Vector%20Databases%20and%20Search) · [09](#Chapter%2009%20%C2%B7%20Lexical%20Retrieval) · [10](#Chapter%2010%20%C2%B7%20Hybrid%20Search%20and%20Ranking) · [11](#Chapter%2011%20%C2%B7%20Advanced%20RAG%20Architectures) · [12](#Chapter%2012%20%C2%B7%20Query%20and%20Retrieval%20Optimization)
- **Evaluation** · [13](#Chapter%2013%20%C2%B7%20Retrieval%20Evaluation) · [14](#Chapter%2014%20%C2%B7%20RAG%20Evaluation) · [15](#Chapter%2015%20%C2%B7%20LLM%20and%20Agent%20Evaluation)
- **Memory** · [16](#Chapter%2016%20%C2%B7%20Context%20Engineering) · [17](#Chapter%2017%20%C2%B7%20Short-Term%20Memory) · [18](#Chapter%2018%20%C2%B7%20Long-Term%20Memory)
- **Agents** · [19](#Chapter%2019%20%C2%B7%20Agent%20Fundamentals) · [20](#Chapter%2020%20%C2%B7%20Agentic%20Design%20Patterns) · [21](#Chapter%2021%20%C2%B7%20Long-Running%20Agents) · [22](#Chapter%2022%20%C2%B7%20Human-in-the-Loop)
- **Multi-agent systems** · [23](#Chapter%2023%20%C2%B7%20Multi-Agent%20Architectures) · [24](#Chapter%2024%20%C2%B7%20Multi-Agent%20Coordination)
- **MCP and skills** · [25](#Chapter%2025%20%C2%B7%20Model%20Context%20Protocol%20%28MCP%29) · [26](#Chapter%2026%20%C2%B7%20Building%20MCP%20Integrations) · [27](#Chapter%2027%20%C2%B7%20Agent%20Skills%20and%20Harness%20Engineering)
- **Safety** · [28](#Chapter%2028%20%C2%B7%20LLM%20Safety) · [29](#Chapter%2029%20%C2%B7%20Agent%20Safety)
- **Production** · [30](#Chapter%2030%20%C2%B7%20Reliability%20and%20Fault%20Tolerance) · [31](#Chapter%2031%20%C2%B7%20Performance%20and%20Cost%20Optimization) · [32](#Chapter%2032%20%C2%B7%20Observability%20and%20Monitoring) · [33](#Chapter%2033%20%C2%B7%20Production%20Gotchas)
- **Projects** · [03](#Project%2003%20%C2%B7%20Design%20an%20article%20fact-checker) · [06](#Project%2006%20%C2%B7%20Design%20search%20over%20ten%20million%20documents) · [20](#Project%2020%20%C2%B7%20From%20a%20research%20paper%20to%20a%20verifiable%20implementation) · [21](#Project%2021%20%C2%B7%20Natural-Language%20Workflow%20Engine) · [23](#Project%2023%20%C2%B7%20Incident%20triage%20under%20a%2090-second%20deadline) · [24](#Project%2024%20%C2%B7%20Code%20review%20and%20API%20docs%20pipeline) · [27](#Project%2027%20%C2%B7%20A%20coding%20assistant%20that%20resumes%20a%20portfolio%20build)

## Part 1 · LLM Fundamentals and Prompt Engineering

### Chapter 01 · Understanding LLMs

![How often did the reply repeat?](01-llms/diagrams/01-llms-concept.png)

> [!question]- Does 85% agreement mean 85% accuracy?
> No. Seventeen replies matched each other. You still need a labelled review to check whether they were right.

> [!example]- Six examples at a glance
> ![LLMs · six experiments](01-llms/diagrams/01-llms-examples.png)
>
> **Open code** · [01](Python.md#01-01) · [02](Python.md#01-02) · [03](Python.md#01-03) · [04](Python.md#01-04) · [05](Python.md#01-05) · [06](Python.md#01-06)

[Full notes](01-llms/README.md) · [Worked example](Python.md#01-04) · [Contents](#Visual%20review)

### Chapter 02 · Prompt Engineering

![Track the inventory after edits](02-prompting/diagrams/02-prompting-concept.png)

> [!question]- Why does apple survive even though the first edit removes it?
> The second edit brings apple back in a different slot. Grade the final set, since the text of the edits mentions every item.

> [!example]- Six examples at a glance
> ![Prompts · six experiments](02-prompting/diagrams/02-prompting-examples.png)
>
> **Open code** · [01](Python.md#02-01) · [02](Python.md#02-02) · [03](Python.md#02-03) · [04](Python.md#02-04) · [05](Python.md#02-05) · [06](Python.md#02-06)

[Full notes](02-prompting/README.md) · [Worked example](Python.md#02-03) · [Contents](#Visual%20review)

### Chapter 03 · Structured Outputs and Reliability

![Valid JSON can still be wrong](03-structured-output/diagrams/03-structured-output-concept.png)

> [!question]- If the schema passes, what can still be wrong?
> The claim may contradict its source. Check the value against the cited passage before accepting it.

> [!example]- Six examples at a glance
> ![Structured output · six checks](03-structured-output/diagrams/03-structured-output-examples.png)
>
> **Open code** · [01](Python.md#03-01) · [02](Python.md#03-02) · [03](Python.md#03-03) · [04](Python.md#03-04) · [05](Python.md#03-05) · [06](Python.md#03-06)

[Full notes](03-structured-output/README.md) · [Worked example](Python.md#03-05) · [Contents](#Visual%20review)

### Project 03 · Design an article fact-checker

![Count only valid votes](03-structured-output/diagrams/03-structured-output-project.png)

> [!question]- One yes and two timeouts arrive. Can the summary mark the claim true?
> No. This example needs two qualifying votes. Keep the claim unresolved and retry only the missing samples.

[Full notes](03-structured-output/Fact-checker.md) · [Worked example](Python.md#03-05) · [Contents](#Visual%20review)

## Part 2 · Tool Calling and Function Execution

### Chapter 04 · Function Calling

![Follow one weather call](04-function-calling/diagrams/04-function-calling-concept.png)

> [!question]- Two calls finish out of order. How does the model know which observation belongs to Pune?
> The host copies the request ID c1 into tool_call_id on the result. Completion order can then vary.

> [!example]- Six examples at a glance
> ![Tools · from schema to reply](04-function-calling/diagrams/04-function-calling-examples.png)
>
> **Open code** · [01](Python.md#04-01) · [02](Python.md#04-02) · [03](Python.md#04-03) · [04](Python.md#04-04) · [05](Python.md#04-05) · [06](Python.md#04-06)

[Full notes](04-function-calling/README.md) · [Worked example](Python.md#04-04) · [Contents](#Visual%20review)

### Chapter 05 · Advanced Tool Calling

![Retry only the missing read](05-tool-orchestration/diagrams/05-tool-orchestration-concept.png)

> [!question]- What should the assistant say if the second stock check times out?
> Show the known price and say availability is unknown. Keep checkout blocked until stock and approval are confirmed.

> [!example]- Six examples at a glance
> ![Orchestration · six decisions](05-tool-orchestration/diagrams/05-tool-orchestration-examples.png)
>
> **Open code** · [01](Python.md#05-01) · [02](Python.md#05-02) · [03](Python.md#05-03) · [04](Python.md#05-04) · [05](Python.md#05-05) · [06](Python.md#05-06)

[Full notes](05-tool-orchestration/README.md) · [Worked example](Python.md#05-02) · [Contents](#Visual%20review)

## Part 3 · Retrieval-Augmented Generation

### Chapter 06 · RAG Fundamentals

![From a file to a cited answer](06-rag/diagrams/06-rag-concept.png)

> [!question]- What should happen if the retriever returns only an unrelated passage?
> Abstain or try a bounded alternative search. A close vector alone cannot support a claim.

> [!example]- Six examples at a glance
> ![RAG · from source to answer](06-rag/diagrams/06-rag-examples.png)
>
> **Open code** · [01](Python.md#06-01) · [02](Python.md#06-02) · [03](Python.md#06-03) · [04](Python.md#06-04) · [05](Python.md#06-05) · [06](Python.md#06-06)

[Full notes](06-rag/README.md) · [Worked example](Python.md#06-04) · [Contents](#Visual%20review)

### Project 06 · Design search over ten million documents

![Search 10 million documents](06-rag/diagrams/06-rag-project.png)

> [!question]- Can a reranker recover an omitted document?
> No. Check filtered candidate recall first. Reranking can only reorder the passages that reached it.

[Full notes](06-rag/Production-RAG.md) · [Worked example](Python.md#06-04) · [Contents](#Visual%20review)

### Chapter 07 · Chunking Strategies

![Keep the method together](07-chunking/diagrams/07-chunking-concept.png)

> [!question]- Why include the decorator in the indexed span?
> It tells the reader how to call the method. A line split can separate that fact from the implementation.

> [!example]- Six examples at a glance
> ![Chunking · six boundary tests](07-chunking/diagrams/07-chunking-examples.png)
>
> **Open code** · [01](Python.md#07-01) · [02](Python.md#07-02) · [03](Python.md#07-03) · [04](Python.md#07-04) · [05](Python.md#07-05) · [06](Python.md#07-06)

[Full notes](07-chunking/README.md) · [Worked example](Python.md#07-04) · [Contents](#Visual%20review)

### Chapter 08 · Vector Databases and Search

![How graph search finds a match](08-vector-search/diagrams/08-vector-search-concept.png)

> [!question]- How would you measure what this approximate search missed?
> Use exact search on the same filtered vectors. Count how many exact top-k neighbours also appear in the approximate top k.

> [!example]- Six examples at a glance
> ![Vectors · six search checks](08-vector-search/diagrams/08-vector-search-examples.png)
>
> **Open code** · [01](Python.md#08-01) · [02](Python.md#08-02) · [03](Python.md#08-03) · [04](Python.md#08-04) · [05](Python.md#08-05) · [06](Python.md#08-06)

[Full notes](08-vector-search/README.md) · [Worked example](Python.md#08-02) · [Contents](#Visual%20review)

### Chapter 09 · Lexical Retrieval

![Why repetitions lose value](09-lexical-search/diagrams/09-lexical-search-concept.png)

> [!question]- At average document length, does tripling the term count triple its BM25 contribution?
> No. With k1 = 1.5 the multiplier rises from 1 to about 1.67. Document frequency determines the separate IDF factor.

> [!example]- Six examples at a glance
> ![Lexical search · six signals](09-lexical-search/diagrams/09-lexical-search-examples.png)
>
> **Open code** · [01](Python.md#09-01) · [02](Python.md#09-02) · [03](Python.md#09-03) · [04](Python.md#09-04) · [05](Python.md#09-05) · [06](Python.md#09-06)

[Full notes](09-lexical-search/README.md) · [Worked example](Python.md#09-03) · [Contents](#Visual%20review)

### Chapter 10 · Hybrid Search and Ranking

![Two rankings, one shortlist](10-hybrid-search/diagrams/10-hybrid-search-concept.png)

> [!question]- Why can B outrank a first-place hit?
> B appears in both lists. Reciprocal rank fusion adds both contributions, so B beats either isolated first place.

> [!example]- Six examples at a glance
> ![Hybrid search · six choices](10-hybrid-search/diagrams/10-hybrid-search-examples.png)
>
> **Open code** · [01](Python.md#10-01) · [02](Python.md#10-02) · [03](Python.md#10-03) · [04](Python.md#10-04) · [05](Python.md#10-05) · [06](Python.md#10-06)

[Full notes](10-hybrid-search/README.md) · [Worked example](Python.md#10-01) · [Contents](#Visual%20review)

### Chapter 11 · Advanced RAG Architectures

![Choose a retrieval path](11-rag-architectures/diagrams/11-rag-architectures-concept.png)

> [!question]- Which path can find callers but miss what a function actually does?
> A call graph captures relationships. Retrieve the source body as well when the question asks about behavior.

> [!example]- Six examples at a glance
> ![Retrieval · six architectures](11-rag-architectures/diagrams/11-rag-architectures-examples.png)
>
> **Open code** · [01](Python.md#11-01) · [02](Python.md#11-02) · [03](Python.md#11-03) · [04](Python.md#11-04) · [05](Python.md#11-05) · [06](Python.md#11-06)

[Full notes](11-rag-architectures/README.md) · [Worked example](Python.md#11-05) · [Contents](#Visual%20review)

### Chapter 12 · Query and Retrieval Optimization

![Split a mixed query by intent](12-retrieval-optimization/diagrams/12-retrieval-optimization-concept.png)

> [!question]- Why keep SESSION_TTL unchanged when rewriting the question?
> It is an exact identifier. A plausible invented synonym can lose the source match. Route the descriptive clause separately.

> [!example]- Six examples at a glance
> ![Retrieval · six optimizations](12-retrieval-optimization/diagrams/12-retrieval-optimization-examples.png)
>
> **Open code** · [01](Python.md#12-01) · [02](Python.md#12-02) · [03](Python.md#12-03) · [04](Python.md#12-04) · [05](Python.md#12-05) · [06](Python.md#12-06)

[Full notes](12-retrieval-optimization/README.md) · [Worked example](Python.md#12-01) · [Contents](#Visual%20review)

## Part 4 · Evaluation and Experimentation

### Chapter 13 · Retrieval Evaluation

![Move the retrieval cutoff](13-retrieval-metrics/diagrams/13-retrieval-metrics-concept.png)

> [!question]- What changes when you include the third passage?
> You recover quota. Recall reaches 2/2, precision rises to 2/3, and the first relevant result stays at rank one.

> [!example]- Six examples at a glance
> ![Retrieval · six measurements](13-retrieval-metrics/diagrams/13-retrieval-metrics-examples.png)
>
> **Open code** · [01](Python.md#13-01) · [02](Python.md#13-02) · [03](Python.md#13-03) · [04](Python.md#13-04) · [05](Python.md#13-05) · [06](Python.md#13-06)

[Full notes](13-retrieval-metrics/README.md) · [Worked example](Python.md#13-02) · [Contents](#Visual%20review)

### Chapter 14 · RAG Evaluation

![What improved RAG recall?](14-rag-evaluation/diagrams/14-rag-evaluation-concept.png)

> [!question]- How much did the larger chunks help with the same encoder?
> Recall rose by 0.355 on these 18 questions. The encoder change at 256 characters moved recall by only 0.003.

> [!example]- Six examples at a glance
> ![RAG · six evaluation checks](14-rag-evaluation/diagrams/14-rag-evaluation-examples.png)
>
> **Open code** · [01](Python.md#14-01) · [02](Python.md#14-02) · [03](Python.md#14-03) · [04](Python.md#14-04) · [05](Python.md#14-05) · [06](Python.md#14-06)

[Full notes](14-rag-evaluation/README.md) · [Worked example](Python.md#14-05) · [Contents](#Visual%20review)

### Chapter 15 · LLM and Agent Evaluation

![Did the ticket really close?](15-agent-evaluation/diagrams/15-agent-evaluation-concept.png)

> [!question]- Why does a trace with five successful steps out of six resolve only half the tickets?
> One failed update leaves its ticket open. Score the saved status separately from step coverage and the wording of the reply.

> [!example]- Six examples at a glance
> ![Agent grading · six checks](15-agent-evaluation/diagrams/15-agent-evaluation-examples.png)
>
> **Open code** · [01](Python.md#15-01) · [02](Python.md#15-02) · [03](Python.md#15-03) · [04](Python.md#15-04) · [05](Python.md#15-05) · [06](Python.md#15-06)

[Full notes](15-agent-evaluation/README.md) · [Worked example](Python.md#15-04) · [Contents](#Visual%20review)

## Part 5 · Context Engineering and Memory

### Chapter 16 · Context Engineering

![Pack a 3,300-token window](16-context/diagrams/16-context-concept.png)

> [!question]- Can the full 1,200-token log fit alongside both functions?
> No. After reserving 2,000 tokens and packing 1,070 for code, only 230 remain. A 140-token summary leaves 90 tokens free.

> [!example]- Six examples at a glance
> ![Context · six budget decisions](16-context/diagrams/16-context-examples.png)
>
> **Open code** · [01](Python.md#16-01) · [02](Python.md#16-02) · [03](Python.md#16-03) · [04](Python.md#16-04) · [05](Python.md#16-05) · [06](Python.md#16-06)

[Full notes](16-context/README.md) · [Worked example](Python.md#16-05) · [Contents](#Visual%20review)

### Chapter 17 · Short-Term Memory

![What survives a restart?](17-short-term-memory/diagrams/17-short-term-memory-concept.png)

> [!question]- Why is the SQLite history still short-term memory?
> The lookup is scoped to one user and thread. Reopening the store restores that thread without including another conversation.

> [!example]- Six examples at a glance
> ![Thread memory · six tests](17-short-term-memory/diagrams/17-short-term-memory-examples.png)
>
> **Open code** · [01](Python.md#17-01) · [02](Python.md#17-02) · [03](Python.md#17-03) · [04](Python.md#17-04) · [05](Python.md#17-05) · [06](Python.md#17-06)

[Full notes](17-short-term-memory/README.md) · [Worked example](Python.md#17-01) · [Contents](#Visual%20review)

### Chapter 18 · Long-Term Memory

![Which preference wins?](18-long-term-memory/diagrams/18-long-term-memory-concept.png)

> [!question]- Does using Go for one script change the next session?
> No. The temporary instruction applies to the current task. A new thread loads the saved C++ preference for u1.

> [!example]- Six examples at a glance
> ![Long-term memory · six rules](18-long-term-memory/diagrams/18-long-term-memory-examples.png)
>
> **Open code** · [01](Python.md#18-01) · [02](Python.md#18-02) · [03](Python.md#18-03) · [04](Python.md#18-04) · [05](Python.md#18-05) · [06](Python.md#18-06)

[Full notes](18-long-term-memory/README.md) · [Worked example](Python.md#18-01) · [Contents](#Visual%20review)

## Part 6 · Building AI Agents

### Chapter 19 · Agent Fundamentals

![How an agent knows to stop](19-agents/diagrams/19-agents-concept.png)

> [!question]- After locate returns billing.py, what sends the graph to END?
> The observation goes back to the model. Its next message has no pending tool calls, so tools_condition ends the graph.

> [!example]- Six examples at a glance
> ![Agents · six control choices](19-agents/diagrams/19-agents-examples.png)
>
> **Open code** · [01](Python.md#19-01) · [02](Python.md#19-02) · [03](Python.md#19-03) · [04](Python.md#19-04) · [05](Python.md#19-05) · [06](Python.md#19-06)

[Full notes](19-agents/README.md) · [Worked example](Python.md#19-06) · [Contents](#Visual%20review)

### Chapter 20 · Agentic Design Patterns

![Correct a missing monitor](20-agent-patterns/diagrams/20-agent-patterns-concept.png)

> [!question]- What information makes the second attempt useful?
> The verifier compares quantities with the original order and returns the missing monitor count. The calculator then uses the trusted unit prices.

> [!example]- Six examples at a glance
> ![Patterns · six feedback loops](20-agent-patterns/diagrams/20-agent-patterns-examples.png)
>
> **Open code** · [01](Python.md#20-01) · [02](Python.md#20-02) · [03](Python.md#20-03) · [04](Python.md#20-04) · [05](Python.md#20-05) · [06](Python.md#20-06)

[Full notes](20-agent-patterns/README.md) · [Worked example](Python.md#20-01) · [Contents](#Visual%20review)

### Project 20 · From a research paper to a verifiable implementation

![Why outliers split off early](20-agent-patterns/diagrams/20-agent-patterns-project.png)

> [!question]- Why can a program exit successfully and still fail this check?
> A working implementation should give isolated points shorter average paths. Check that behavior over many random trees, even when the program prints a result.

[Full notes](20-agent-patterns/Paper-to-code.md) · [Worked example](Python.md#20-05) · [Contents](#Visual%20review)

### Chapter 21 · Long-Running Agents

![Crash after charging an order](21-durable-agents/diagrams/21-durable-agents-concept.png)

> [!question]- What prevents a second charge when the worker restarts?
> The ledger enforces uniqueness on order7/pay. Replaying the same operation leaves the original charge intact and lets the worker save completion.

> [!example]- Six examples at a glance
> ![Durable work · six checks](21-durable-agents/diagrams/21-durable-agents-examples.png)
>
> **Open code** · [01](Python.md#21-01) · [02](Python.md#21-02) · [03](Python.md#21-03) · [04](Python.md#21-04) · [05](Python.md#21-05) · [06](Python.md#21-06)

[Full notes](21-durable-agents/README.md) · [Worked example](Python.md#21-01) · [Contents](#Visual%20review)

### Project 21 · Natural-Language Workflow Engine

![When can a schedule run?](21-durable-agents/diagrams/21-durable-agents-project.png)

> [!question]- A test succeeds. Can tomorrow’s digest run automatically?
> Only after the user approves and activates the workflow. Test mode allows edits without enabling scheduled execution.

[Full notes](21-durable-agents/Workflow-engine.md) · [Worked example](Python.md#21-02) · [Contents](#Visual%20review)

### Chapter 22 · Human-in-the-Loop

![Approval belongs to a revision](22-human-approval/diagrams/22-human-approval-concept.png)

> [!question]- Can an approval for revision 1 authorize a later edit?
> No. Reload the pending action by thread ID, check its revision and validate the current arguments before executing.

> [!example]- Six examples at a glance
> ![Human review · six decisions](22-human-approval/diagrams/22-human-approval-examples.png)
>
> **Open code** · [01](Python.md#22-01) · [02](Python.md#22-02) · [03](Python.md#22-03) · [04](Python.md#22-04) · [05](Python.md#22-05) · [06](Python.md#22-06)

[Full notes](22-human-approval/README.md) · [Worked example](Python.md#22-04) · [Contents](#Visual%20review)

## Part 7 · Multi-Agent Systems

### Chapter 23 · Multi-Agent Architectures

![Who owns the next action?](23-multi-agent/diagrams/23-multi-agent-concept.png)

> [!question]- A specialist returns a finding to the coordinator. Was that a handoff?
> That was delegation. The coordinator still owns synthesis. In a handoff, the receiving agent takes over the next decision.

> [!example]- Six examples at a glance
> ![Specialists · six ways to share](23-multi-agent/diagrams/23-multi-agent-examples.png)
>
> **Open code** · [01](Python.md#23-01) · [02](Python.md#23-02) · [03](Python.md#23-03) · [04](Python.md#23-04) · [05](Python.md#23-05) · [06](Python.md#23-06)

[Full notes](23-multi-agent/README.md) · [Worked example](Python.md#23-02) · [Contents](#Visual%20review)

### Project 23 · Incident triage under a 90-second deadline

![Order the incident evidence](23-multi-agent/diagrams/23-multi-agent-project.png)

> [!question]- What changes if the release came after the first timeout?
> It cannot explain the onset of earlier timeouts. Revisit earlier events and record uncertainty before recommending action.

[Full notes](23-multi-agent/Incident-triage.md) · [Worked example](Python.md#23-01) · [Contents](#Visual%20review)

### Chapter 24 · Multi-Agent Coordination

![A failed parent blocks the join](24-coordination/diagrams/24-coordination-concept.png)

> [!question]- Can the summary start once both workers have finished running?
> Only when both succeeded. The scheduler can mark a failed task as processed while the application blocks its dependants.

> [!example]- Six examples at a glance
> ![Coordination · six checks](24-coordination/diagrams/24-coordination-examples.png)
>
> **Open code** · [01](Python.md#24-01) · [02](Python.md#24-02) · [03](Python.md#24-03) · [04](Python.md#24-04) · [05](Python.md#24-05) · [06](Python.md#24-06)

[Full notes](24-coordination/README.md) · [Worked example](Python.md#24-01) · [Contents](#Visual%20review)

### Project 24 · Code review and API docs pipeline

![Trace a change to the API](24-coordination/diagrams/24-coordination-project.png)

> [!question]- Which branch needs a public documentation update?
> Follow callers from format_currency to create_payment and POST /v1/payments. The internal report has no public route.

[Full notes](24-coordination/Code-review-pipeline.md) · [Worked example](Python.md#24-04) · [Contents](#Visual%20review)

## Part 8 · MCP, Skills, and Agent Harnesses

### Chapter 25 · Model Context Protocol (MCP)

![One MCP session on the wire](25-mcp/diagrams/25-mcp-concept.png)

> [!question]- How does the client know which request a tool result answers?
> Match the JSON-RPC ID within this session. The initialized notification carries no request ID and expects no reply.

> [!example]- Six examples at a glance
> ![MCP · six session checks](25-mcp/diagrams/25-mcp-examples.png)
>
> **Open code** · [01](Python.md#25-01) · [02](Python.md#25-02) · [03](Python.md#25-03) · [04](Python.md#25-04) · [05](Python.md#25-05) · [06](Python.md#25-06)

[Full notes](25-mcp/README.md) · [Worked example](Python.md#25-01) · [Contents](#Visual%20review)

### Chapter 26 · Building MCP Integrations

![Where a file read is checked](26-mcp-integrations/diagrams/26-mcp-integrations-concept.png)

> [!question]- Does allowing read_repo_file let the agent read any path?
> No. The server resolves the requested path and verifies it is a file under sample_repo. The host also filters available tools.

> [!example]- Six examples at a glance
> ![MCP integration · six steps](26-mcp-integrations/diagrams/26-mcp-integrations-examples.png)
>
> **Open code** · [01](Python.md#26-01) · [02](Python.md#26-02) · [03](Python.md#26-03) · [04](Python.md#26-04) · [05](Python.md#26-05) · [06](Python.md#26-06)

[Full notes](26-mcp-integrations/README.md) · [Worked example](Python.md#26-01) · [Contents](#Visual%20review)

### Chapter 27 · Agent Skills and Harness Engineering

![Load only the relevant skill](27-skills/diagrams/27-skills-concept.png)

> [!question]- Can a skill grant permission to run one of its scripts?
> No. The host controls permissions. Loading a skill supplies task instructions, and its referenced files can be read separately when needed.

> [!example]- Six examples at a glance
> ![Harness · six responsibilities](27-skills/diagrams/27-skills-examples.png)
>
> **Open code** · [01](Python.md#27-01) · [02](Python.md#27-02) · [03](Python.md#27-03) · [04](Python.md#27-04) · [05](Python.md#27-05) · [06](Python.md#27-06)

[Full notes](27-skills/README.md) · [Worked example](Python.md#27-02) · [Contents](#Visual%20review)

### Project 27 · A coding assistant that resumes a portfolio build

![Recover only unfinished work](27-skills/diagrams/27-skills-project.png)

> [!question]- A receipt is replayed during recovery. Should spend increase?
> Count each provider call ID once. A replayed receipt has the original ID. A new model call needs a new one.

[Full notes](27-skills/Portfolio.md) · [Worked example](Python.md#27-05) · [Contents](#Visual%20review)

## Part 9 · AI Safety and Guardrails

### Chapter 28 · LLM Safety

![Protect both sides of the model](28-llm-safety/diagrams/28-llm-safety-concept.png)

> [!question]- Why scan tool results if the original request passed?
> A tool can bring in fresh personal data or untrusted instructions. Filter that content before the model sees it and check the reply before release.

> [!example]- Six examples at a glance
> ![LLM safety · six checks](28-llm-safety/diagrams/28-llm-safety-examples.png)
>
> **Open code** · [01](Python.md#28-01) · [02](Python.md#28-02) · [03](Python.md#28-03) · [04](Python.md#28-04) · [05](Python.md#28-05) · [06](Python.md#28-06)

[Full notes](28-llm-safety/README.md) · [Worked example](Python.md#28-05) · [Contents](#Visual%20review)

### Chapter 29 · Agent Safety

![The host decides what runs](29-agent-safety/diagrams/29-agent-safety-concept.png)

> [!question]- Can a high approval score override a hard discount cap?
> No. Apply hard limits first. Only actions that pass those checks can proceed to any required human review.

> [!example]- Six examples at a glance
> ![Agent safety · six checks](29-agent-safety/diagrams/29-agent-safety-examples.png)
>
> **Open code** · [01](Python.md#29-01) · [02](Python.md#29-02) · [03](Python.md#29-03) · [04](Python.md#29-04) · [05](Python.md#29-05) · [06](Python.md#29-06)

[Full notes](29-agent-safety/README.md) · [Worked example](Python.md#29-05) · [Contents](#Visual%20review)

## Part 10 · Production AI Engineering

### Chapter 30 · Reliability and Fault Tolerance

![When to pause retries](30-reliability/diagrams/30-reliability-concept.png)

> [!question]- What happens if the first probe after cooldown fails?
> The breaker reopens for another cooldown. Keep ordinary calls away from the failing service and use an approved fallback if one is available.

> [!example]- Six examples at a glance
> ![Reliability · six safeguards](30-reliability/diagrams/30-reliability-examples.png)
>
> **Open code** · [01](Python.md#30-01) · [02](Python.md#30-02) · [03](Python.md#30-03) · [04](Python.md#30-04) · [05](Python.md#30-05) · [06](Python.md#30-06)

[Full notes](30-reliability/README.md) · [Worked example](Python.md#30-03) · [Contents](#Visual%20review)

### Chapter 31 · Performance and Cost Optimization

![When prefix caching pays off](31-cost-and-latency/diagrams/31-cost-and-latency-concept.png)

> [!question]- Why can caching cost more than sending every prompt fresh?
> In this example, each cache write costs more than a fresh read. Without later hits the extra write cost is never recovered.

> [!example]- Six examples at a glance
> ![Performance · six trade-offs](31-cost-and-latency/diagrams/31-cost-and-latency-examples.png)
>
> **Open code** · [01](Python.md#31-01) · [02](Python.md#31-02) · [03](Python.md#31-03) · [04](Python.md#31-04) · [05](Python.md#31-05) · [06](Python.md#31-06)

[Full notes](31-cost-and-latency/README.md) · [Worked example](Python.md#31-05) · [Contents](#Visual%20review)

### Chapter 32 · Observability and Monitoring

![Why 1,400 ms of work takes 1 s](32-observability/diagrams/32-observability-concept.png)

> [!question]- If the shorter check takes 100 ms less, how much sooner does this request finish?
> It finishes at the same time. The 600 ms check still determines when synthesis can start. Both checks contribute to total work.

> [!example]- Six examples at a glance
> ![Observability · six questions](32-observability/diagrams/32-observability-examples.png)
>
> **Open code** · [01](Python.md#32-01) · [02](Python.md#32-02) · [03](Python.md#32-03) · [04](Python.md#32-04) · [05](Python.md#32-05) · [06](Python.md#32-06)

[Full notes](32-observability/README.md) · [Worked example](Python.md#32-02) · [Contents](#Visual%20review)

### Chapter 33 · Production Gotchas

![A calendar can change mid-run](33-production-gotchas/diagrams/33-production-gotchas-concept.png)

> [!question]- Why can the second request for Tuesday fail when the first succeeds?
> The first booking consumed the slot. Recheck the live calendar before every commit and stop if the same proposal keeps returning unchanged.

> [!example]- Six examples at a glance
> ![Production · six failure tests](33-production-gotchas/diagrams/33-production-gotchas-examples.png)
>
> **Open code** · [01](Python.md#33-01) · [02](Python.md#33-02) · [03](Python.md#33-03) · [04](Python.md#33-04) · [05](Python.md#33-05) · [06](Python.md#33-06)

[Full notes](33-production-gotchas/README.md) · [Worked example](Python.md#33-05) · [Contents](#Visual%20review)
