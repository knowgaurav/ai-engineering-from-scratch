"""Separate tools, resources and prompt templates."""

from mcp.server.fastmcp import FastMCP
import asyncio

app = FastMCP("policy")


@app.resource("policy://billing/refunds")
def terms() -> str:
    return "Starter refunds: 14 days"


@app.prompt()
def explain(plan: str) -> str:
    return f"Explain the refund conditions for {plan}. Cite the policy."


@app.tool()
def eligible(elapsed_days: int) -> bool:
    return 0 <= elapsed_days <= 14


async def inspect_catalog():
    print("Data", [str(r.uri) for r in await app.list_resources()])
    print("Template", [p.name for p in await app.list_prompts()])
    print("Action", [t.name for t in await app.list_tools()])
    print("Boundary", [(n, eligible(n)) for n in (14, 15)])


if __name__ == "__main__":
    asyncio.run(inspect_catalog())
