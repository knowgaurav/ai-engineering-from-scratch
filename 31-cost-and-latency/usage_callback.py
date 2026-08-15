"""Price LangChain token usage with cache reads."""

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain.messages import AIMessage
from cost import request_cost
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01-llms"))
from chat_model import chat


def receipt(cached):
    # Synthetic provider usage for a controlled comparison.
    return AIMessage(
        content="Ten seats",
        response_metadata={"model_name": "demo"},
        usage_metadata={
            "input_tokens": 1000,
            "output_tokens": 20,
            "total_tokens": 1020,
            "input_token_details": {"cache_read": cached},
        },
    )


model = chat(receipt(0), receipt(800))
meter = UsageMetadataCallbackHandler()
for _ in range(2):
    model.invoke("What is the seat cap?", config={"callbacks": [meter]})
usage = meter.usage_metadata["demo"]
cached = usage["input_token_details"]["cache_read"]
print(usage)
print("With cache", request_cost(usage["input_tokens"], cached, usage["output_tokens"]))
print("No cache", request_cost(usage["input_tokens"], 0, usage["output_tokens"]))
assert cached == 800 and usage["input_tokens"] == 2000
