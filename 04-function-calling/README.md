---
aliases: ["04 · Function Calling", "Tool dispatch"]
tags: [ai/tools]
---

# 04 · Function Calling

A weather question needs a recent observation. The model can request a lookup, but the host owns the actual call, its permissions and the result returned to the conversation.

![Follow one weather call](diagrams/04-function-calling-concept.png)

> [!question]- Two calls finish out of order. How does the model know which observation belongs to Pune?
> The host copies the request ID c1 into tool_call_id on the result. Completion order can then vary.

[Visual review](../Visual-Review.md#Chapter%2004%20%C2%B7%20Function%20Calling) · [Worked example](../Python.md#04-04) · [Message types](https://docs.langchain.com/oss/python/langchain/messages)

## Topics and examples

> [!example]- Six examples at a glance
> ![Tools · from schema to reply](diagrams/04-function-calling-examples.png)
>
> **Open code** · [01](../Python.md#04-01) · [02](../Python.md#04-02) · [03](../Python.md#04-03) · [04](../Python.md#04-04) · [05](../Python.md#04-05) · [06](../Python.md#04-06)

1. [Discover tools and inspect required fields](../Python.md#04-01) · [registry.py](registry.py)
2. [Compare overlapping and specific tool descriptions](../Python.md#04-02) · [calibration.py](calibration.py)
3. [Reject malformed and extra tool arguments](../Python.md#04-03) · [arguments.py](arguments.py)
4. [Return a result with its original call ID](../Python.md#04-04) · [weather_tool.py](weather_tool.py)
5. [Handle missing arguments across conversation turns](../Python.md#04-05) · [followup.py](followup.py)
6. **[Run a LangChain agent with a typed weather tool](../Python.md#04-06)** · [tool_agent.py](tool_agent.py)

`@tool` exposes the schema. `create_agent` matches each tool result to its call ID. [All examples](../Python.md#ch04)

## Revision notes

### Follow one call

1. **Register** a callable under a stable name. Expose a description and JSON argument schema for each available tool.
2. **Select** the relevant definitions for the model. It may answer directly or propose a call with a name, arguments and an ID.
3. **Validate** the name against the registry. Parse the arguments, check types and enforce allowed values before dispatch.
4. **Execute** the handler. Return a structured result or a specific error tied to the original call ID.
5. **Continue** the conversation. The model can use the observation, request more data or return a final answer. Stop after a bounded number of calls.

### Worked example

For “Should I carry an umbrella in Pune?”, a weather tool returns rain. The application passes that observation back with its call ID. A follow-up can then reference the forecast without repeating the lookup.

The example uses a local fixture and a scripted model turn. Changing the city to an unknown location produces an explicit unavailable result.

### When several tools accept the same arguments

Compare the **current**, **forecast** and **history** tools. They share a location argument, so argument validity cannot detect a routing error. “Weather in Tokyo” is ambiguous. “Tokyo tomorrow” should never call history. The calibration exercise holds 50 questions fixed and changes only the descriptions. Compare per-tool confusion counts as well as overall accuracy. Set aside ambiguous prompts with an agreed clarification policy.

## Interview questions

**Why keep the call ID?**  
Parallel requests may finish in a different order from the one in which they were issued.

**What if the model proposes an unknown function?**  
Reject it and return the allowed capabilities or ask for clarification.

**Why validate arguments twice?**  
The schema guides generation. The host must also enforce permissions and runtime constraints.

## Quick revision

- Register named tools.
- Validate before dispatch.
- Match observations to calls.

**Related** · [Model Context Protocol (MCP)](../25-mcp/README.md) · [Agent Safety](../29-agent-safety/README.md)

---

[← Previous](../03-structured-output/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../05-tool-orchestration/README.md)
