---
aliases: ["25 · Model Context Protocol (MCP)", "MCP discovery"]
tags: [ai/mcp]
---

# 25 · Model Context Protocol (MCP)

**Model Context Protocol (MCP)** is an open standard ("USB-C for AI apps") decoupling tool integrations from agent code. Instead of writing custom wrappers for GitHub, filesystems or browsers in every app, teams connect through one protocol.

![One MCP session on the wire](diagrams/25-mcp-concept.png)

> [!question]- How does the client know which request a tool result answers?
> Match the JSON-RPC ID within this session. The initialized notification carries no request ID and expects no reply.

[Visual review](../Visual-Review.md#Chapter%2025%20%C2%B7%20Model%20Context%20Protocol%20%28MCP%29) · [Worked example](../Python.md#25-01) · [MCP lifecycle](https://modelcontextprotocol.io/specification/2025-06-18/basic/lifecycle) · [Tools](https://modelcontextprotocol.io/specification/2025-06-18/server/tools)

## Topics and examples

> [!example]- Six examples at a glance
> ![MCP · six session checks](diagrams/25-mcp-examples.png)
>
> **Open code** · [01](../Python.md#25-01) · [02](../Python.md#25-02) · [03](../Python.md#25-03) · [04](../Python.md#25-04) · [05](../Python.md#25-05) · [06](../Python.md#25-06)

1. [Trace MCP initialization, discovery and calls](../Python.md#25-01) · [discovery.py](discovery.py)
2. [Separate tools, resources and prompt templates](../Python.md#25-02) · [catalog.py](catalog.py)
3. [Resolve server settings without exposing values](../Python.md#25-03) · [configuration.py](configuration.py)
4. [Keep same-named tools on separate sessions](../Python.md#25-04) · [routing.py](routing.py)
5. [Match responses by ID across concurrent requests](../Python.md#25-05) · [correlation.py](correlation.py)
6. **[Discover and filter LangChain MCP tools](../Python.md#25-06)** · [mcp_catalog.py](mcp_catalog.py)

`MultiServerMCPClient` discovers three tools. Expose only `find_symbol` to the agent. [All examples](../Python.md#ch25)

## Revision notes

### Architecture, lifecycle and transports

- **Host** — owns UX, LLM calls, permissions and client lifecycle.
- **Client** — holds a **1:1 session** with one server and sends JSON-RPC 2.0 requests (`MultiServerMCPClient` manages one client per server).
- **Server** — exposes **tools** (actions + JSON schemas), **resources** (data) and **prompts** (templates).

![Model Context Protocol (MCP) · worked example](diagrams/flow.svg)

Each session runs a JSON-RPC 2.0 lifecycle: `initialize` (capabilities) → `tools/list` (schemas) → `tools/call` (execution + `isError`). Because MCP clients are asynchronous, attaching MCP tools moves `build_agent`, checkpointers and invocation to `async`/`ainvoke`.

| Transport | Where server runs | Typical use |
|---|---|---|
| **`stdio`** | Local child process (`npx`, `python`, `docker`) | Filesystem, GitHub/Playwright CLI, custom FastMCP |
| Streamable HTTP | Remote HTTP host | Shared team or vendor-hosted servers |

Keep secrets out of checked-in configs (`mcp_servers.json` at package root) via `${GITHUB_TOKEN}` from `.env`, and inject `${CWD}` at launch to scope filesystem access. Never name local modules `mcp.py` (shadows the SDK).

### Worked example

[discovery.py](discovery.py) traces JSON-RPC 2.0 frames (`initialize`, `tools/list`, ok/error `tools/call`), expands `${CWD}` to `sample_repo/` while flagging unset `${GITHUB_TOKEN}`, namespaces colliding `search_code` tools (`github.search_code`, `docs.search_code`), drops disconnected `playwright` and blocks unauthorized writes with `PermissionError`.

## Interview questions

**How does MCP differ from ordinary Python tool functions?**  
Python tools live inside one app; MCP standardizes client–server discovery and execution across languages and apps.

**Why does a host open one client per server?**  
Each server has independent session state, capabilities, transport and failure lifecycle.

**What changes in the runtime when attaching MCP tools?**  
Discovery and calls are async, requiring `async` setup (`await get_mcp_tools()`) and `await agent.ainvoke(...)`.

## Quick revision

- Host owns UX, model and policy; each client holds a 1:1 session with one server.
- Trace JSON-RPC 2.0: `initialize` → `tools/list` → `tools/call` (check `isError`).
- Use `stdio` locally and Streamable HTTP remotely.
- Expand `${SECRET}` and `${CWD}` at load time; namespace duplicate tool names.

**Related** · [Function Calling](../04-function-calling/README.md) · [Building MCP Integrations](../26-mcp-integrations/README.md) · [Agent Skills and Harness Engineering](../27-skills/README.md)

---

[← Previous](../24-coordination/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../26-mcp-integrations/README.md)
