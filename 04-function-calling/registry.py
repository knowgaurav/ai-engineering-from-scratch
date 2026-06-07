"""Discover tools and inspect required fields."""

from weather_tool import SCHEMA, TOOLS
from inspect import signature, Parameter


def register(schema):
    handler = TOOLS[schema["name"]]
    required = {
        k
        for k, p in signature(handler).parameters.items()
        if p.default is Parameter.empty
    }
    declared = set(schema["parameters"]["required"])
    if required != declared:
        raise ValueError(f"Handler requires {required}, schema declares {declared}")
    return schema["name"], handler.__name__


for fields in [["city"], ["location"]]:
    try:
        print(
            register(
                {**SCHEMA, "parameters": {**SCHEMA["parameters"], "required": fields}}
            )
        )
    except ValueError as exc:
        print(exc)
