"""Reject malformed and extra tool arguments."""

from weather_tool import dispatch

for i, raw in enumerate(
    ['{"city":"Pune"}', '{"city":3}', '{"city":"Tokyo","extra":true}', '{"city":']
):
    try:
        print(dispatch({"id": f"call-{i}", "name": "weather", "arguments": raw}))
    except ValueError as error:
        print(i, "invalid", error)
