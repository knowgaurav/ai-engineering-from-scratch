"""Replace implicit expectations with a response contract."""

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    issues: list[str] = Field(max_length=1)


prompt = "Return one issue at most. If clean, return an empty issues list."
print(prompt, Review.model_json_schema()["properties"])
for reply in ['{"issues":[]}', '{"issues":["Typo","Spacing"]}', '{"comment":"OK"}']:
    try:
        print(Review.model_validate_json(reply))
    except ValidationError as e:
        print("Repair", e.errors()[0]["msg"])
