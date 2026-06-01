"""Strict structure plus a cross-field rule. Requires pydantic v2."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class Day(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    day: int = Field(ge=1)
    activities: list[str] = Field(min_length=1)


class Trip(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    destination: str = Field(min_length=1)
    duration: int = Field(ge=1, le=30)
    budget: Literal["low", "medium", "high"]
    daily_plan: list[Day]

    @model_validator(mode="after")
    def complete_plan(self):
        if [d.day for d in self.daily_plan] != list(range(1, self.duration + 1)):
            raise ValueError("Supply exactly one entry per day in order")
        return self


if __name__ == "__main__":
    print("Required:", Trip.model_json_schema()["required"])
    draft = dict(
        destination="Pune",
        duration=2,
        budget="low",
        daily_plan=[{"day": 1, "activities": ["Museum"]}],
    )
    try:
        Trip.model_validate(draft)
    except ValidationError as error:
        print(error.errors()[0]["msg"])
    draft["daily_plan"].append({"day": 2, "activities": ["Walking tour"]})
    print(Trip.model_validate(draft).model_dump_json(indent=2))
