---
aliases: ["26 · Building MCP Integrations", "FastMCP"]
tags: [ai/mcp]
---

# 26 · Building MCP Integrations

Wrap the smallest useful capability in an MCP server and keep its execution root narrow. Unrestricted filesystem or shell servers expand blast radius without improving the task.

![Where a file read is checked](diagrams/26-mcp-integrations-concept.png)

> [!question]- Does allowing read_repo_file let the agent read any path?
> No. The server resolves the requested path and verifies it is a file under sample_repo. The host also filters available tools.

[Visual review](../Visual-Review.md#Chapter%2026%20%C2%B7%20Building%20MCP%20Integrations) · [Worked example](../Python.md#26-01)

## Topics and examples

> [!example]- Six examples at a glance
> ![MCP integration · six steps](diagrams/26-mcp-integrations-examples.png)
>
> **Open code** · [01](../Python.md#26-01) · [02](../Python.md#26-02) · [03](../Python.md#26-03) · [04](../Python.md#26-04) · [05](../Python.md#26-05) · [06](../Python.md#26-06)

1. [Expose scoped tools through FastMCP](../Python.md#26-01) · [server.py](server.py)
2. [Launch a local server over stdio](../Python.md#26-02) · [client.py](client.py)
3. [Call MCP tools through the LangChain adapter](../Python.md#26-03) · [adapter.py](adapter.py)
4. [Separate repository and filesystem permissions](../Python.md#26-04) · [server_scope.py](server_scope.py)
5. [Bound browser work with independent tool limits](../Python.md#26-05) · [browser_budget.py](browser_budget.py)
6. **[Run an asynchronous LangChain agent over MCP](../Python.md#26-06)** · [mcp_agent.py](mcp_agent.py)

`ainvoke` runs the lookup. Recover the tool message with `aget_state` and `AsyncSqliteSaver`. [All examples](../Python.md#ch26)

## Revision notes

### External integrations

Configure `MultiServerMCPClient` with one entry per server. Discover tools with `await client.get_tools()` and apply an allowlist before agent creation.

| Integration | Launch / transport | Auth & execution boundary |
|---|---|---|
| **GitHub MCP** | `npx -y @modelcontextprotocol/server-github` (`stdio`) | Fine-grained `${GITHUB_TOKEN}` in `.env` scoped to selected repos |
| **Filesystem MCP** | `npx -y @modelcontextprotocol/server-filesystem ${CWD}` (`stdio`) | Runtime `${CWD}` root; rejects parent escapes |
| **Playwright MCP** | `npx @playwright/mcp@latest` (`stdio`) | Isolated browser, separate model and tool budgets |
| **Custom FastMCP** | `python server.py` (`stdio` or HTTP) | Typed Python tools pinned to approved paths/commands |

[browser_budget.py](browser_budget.py) runs LangChain’s `ModelCallLimitMiddleware` and `ToolCallLimitMiddleware` with `run_limit` and `exit_behavior="end"`. A simulated page loads on the third poll. Compare stopping after two model calls with blocking the third snapshot.

### Building a scoped FastMCP server

**FastMCP** turns typed Python functions and docstrings into MCP tool schemas. Over `stdio`, the host spawns a child process speaking framed JSON-RPC on `stdin`/`stdout`, so log only to `stderr`. Always check `result.isError`: transport succeeds even when the tool rejects bad input.

### Worked example

Run [client.py](client.py). It spawns [server.py](server.py) over real `stdio`, traces `initialize`, `tools/list` and `tools/call`, locates `AuditEventType.PERMISSION_DENIED` (`audit.py:29`, `tasks.py:22`), reads 8 lines of `audit.py`, and verifies `isError=True` on path traversal (`../README.md`) and a missing symbol.

## Interview questions

**Why must a `stdio` MCP server never print logs to `stdout`?**  
`stdout` carries framed JSON-RPC traffic; stray prints corrupt the stream, so logs belong on `stderr`.

**Why pair Playwright MCP with `ToolCallLimitMiddleware` and `ModelCallLimitMiddleware`?**  
Browser automation easily enters retry loops that burn tokens unless hard call limits halt the run.

**Why check `result.isError` after `call_tool`?**  
Transport delivery succeeds even when the tool returns a validation or domain error.

## Quick revision

- Reuse standard MCP servers (GitHub, Filesystem, Playwright) and keep custom FastMCP tools narrow.
- Scope `${CWD}`, tokens and call-limit middleware explicitly (especially for browser MCP).
- Log to `stderr` on `stdio` servers and check `result.isError` on every call.

**Related** · [Model Context Protocol (MCP)](../25-mcp/README.md) · [Agent Skills and Harness Engineering](../27-skills/README.md) · [Agent Safety](../29-agent-safety/README.md)

---

[← Previous](../25-mcp/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../27-skills/README.md)
