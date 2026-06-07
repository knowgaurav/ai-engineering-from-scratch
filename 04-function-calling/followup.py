"""Handle missing arguments across conversation turns."""

import json
from weather_tool import dispatch


def ask(turns):
    city = None
    for message in turns:
        city = message.get("city", city)
        if not city:
            print("Which city?")
            continue
        reply = dispatch(
            {"id": "w1", "name": "weather", "arguments": json.dumps({"city": city})}
        )
        observation = json.loads(reply["content"])
        if "error" in observation:
            return "No current observation"
        return f"{city}: {observation['condition']}"
    return "Waiting for a city"


for city in ["Pune", "Oslo"]:
    print(ask([{"intent": "weather"}, {"city": city}]))
