"""Reject duplicate skills during discovery."""

from skills import SkillRegistry, _seed_demo_skills
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copytree

with TemporaryDirectory() as temp:
    base = Path(temp)
    _seed_demo_skills(base)
    registry = SkillRegistry(base)
    registry.discover()
    print(registry.build_skills_prompt())
    copytree(base / "python_debug", base / "duplicate")
    try:
        SkillRegistry(base).discover()
    except ValueError as err:
        print("Rejected:", err)
    else:
        raise AssertionError("Ambiguous registry")
