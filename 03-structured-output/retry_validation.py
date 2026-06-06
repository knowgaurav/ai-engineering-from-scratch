"""Repair invalid responses within a retry limit."""

from itinerary import Trip
from pydantic import ValidationError


def validate(drafts, limit):
    for n, draft in enumerate(drafts[:limit], 1):
        try:
            return Trip.model_validate_json(draft)
        except ValidationError as exc:
            for issue in exc.errors():
                print("Attempt", n, issue["loc"], issue["msg"])
    return "Ask for clarification"


drafts = [
    '{"duration":0}',
    '{"destination":"Pune","duration":1,"budget":"low","daily_plan":[{"day":1,"activities":["Museum"]}]}',
]
for budget in (1, 2):
    print(validate(drafts, budget))
