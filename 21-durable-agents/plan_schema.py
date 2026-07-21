"""Validate structured tasks before execution."""

from pydantic import BaseModel, Field, model_validator, ValidationError
from graphlib import TopologicalSorter


class Task(BaseModel):
    name: str
    needs: list[str] = Field(default_factory=list)
    acceptance: str = Field(min_length=5)


class Plan(BaseModel):
    tasks: list[Task] = Field(min_length=1)

    @model_validator(mode="after")
    def dependencies(self):
        deps = {t.name: t.needs for t in self.tasks}
        if len(deps) != len(self.tasks):
            raise ValueError("Duplicate task")
        if any(set(group) - deps.keys() for group in deps.values()):
            raise ValueError("Unknown parent")
        TopologicalSorter(deps).prepare()
        return self


for dep in ["brief", "page", "missing"]:
    try:
        print(
            Plan(
                tasks=[
                    Task(name="brief", acceptance="List evidence"),
                    Task(name="page", needs=[dep], acceptance="Cite sources"),
                ]
            )
        )
    except ValidationError as e:
        print(dep, e.errors()[0]["msg"])
