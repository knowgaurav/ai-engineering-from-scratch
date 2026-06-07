"""Replay the model side of a weather request using local data."""

import json

OBSERVATIONS = {"Pune": {"condition": "rain", "temperature_c": 23}}


def weather(city):
    return OBSERVATIONS.get(city, {"error": "no observation"})


TOOLS = {"weather": weather}
SCHEMA = {
    "name": "weather",
    "description": "Read the weather observation for one city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
}


def dispatch(call):
    args = json.loads(call["arguments"])
    if call["name"] not in TOOLS:
        raise ValueError("Unknown tool")
    if not isinstance(args, dict) or set(args) != {"city"}:
        raise ValueError("Expected a city")
    if not isinstance(args["city"], str) or not args["city"].strip():
        raise ValueError("Invalid city")
    result = TOOLS[call["name"]](**args)
    return {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)}


if __name__ == "__main__":
    call = {"id": "c1", "name": "weather", "arguments": '{"city":"Pune"}'}
    print("Definition:", SCHEMA)
    print("Request:", call)
    reply = dispatch(call)
    print("Observation:", reply)
    print(
        "Carry an umbrella."
        if json.loads(reply["content"]).get("condition") == "rain"
        else "Check the latest forecast."
    )
