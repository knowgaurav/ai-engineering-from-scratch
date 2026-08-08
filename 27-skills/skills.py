"""Three-tier progressive skill disclosure using a local registry.

Demonstrates:
- Level 1 (Metadata, always loaded): scan `.assistant/skills/*/SKILL.md` YAML frontmatter
  and inject only compact metadata (name, description, when_to_use) into SYSTEM_PROMPT.
- Level 2 (Instructions, on demand): `load_skill(name)` loads only the chosen skill body
  and lists available support files without loading other skills.
- Level 3 (Support resources, on demand): `read_support_file(name, rel_path)` reads a
  referenced script/template while blocking parent-directory traversal.
- Clear failure handling: unknown skills return an actionable error listing valid skills;
  malformed frontmatter and duplicate skill names are rejected during discovery.
"""

from __future__ import annotations

from pathlib import Path
import re
from tempfile import TemporaryDirectory

SKILL_FILENAME = "SKILL.md"


class SkillNotFoundError(Exception):
    """Raised when the agent requests a skill that is not registered."""


def parse_skill_file(path: Path) -> tuple[dict[str, str], str]:
    """Parse `---` YAML frontmatter + markdown body; reject missing/unclosed metadata."""
    text = path.read_text(encoding="utf-8")
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)", text, re.DOTALL)
    if not match:
        raise ValueError(f"{path.name}: missing or unclosed YAML frontmatter")
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"{path.name}: malformed frontmatter line '{line}'")
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    if not meta.get("name") or not meta.get("description"):
        raise ValueError(f"{path.name}: frontmatter requires 'name' and 'description'")
    return meta, match.group(2).strip()


class SkillRegistry:
    """In-memory catalog of skills discovered under `.assistant/skills/`."""

    def __init__(self, skills_dir: Path) -> None:
        self._skills_dir = skills_dir.resolve()
        self._skills: dict[str, dict] = {}
        self.loaded_bodies: list[str] = []

    def discover(self) -> list[str]:
        """Level 1: scan folders, validate frontmatter, reject duplicates."""
        self._skills.clear()
        skipped: list[str] = []
        for skill_dir in sorted(self._skills_dir.iterdir()):
            if not skill_dir.is_dir():
                continue
            skill_file = skill_dir / SKILL_FILENAME
            if not skill_file.exists():
                skipped.append(f"{skill_dir.name} (missing {SKILL_FILENAME})")
                continue
            meta, body = parse_skill_file(skill_file)
            name = meta["name"]
            if name in self._skills:
                raise ValueError(f"Duplicate skill name '{name}' in {skill_dir.name}")
            support = sorted(
                str(f.relative_to(skill_dir))
                for f in skill_dir.rglob("*")
                if f.is_file() and f.name != SKILL_FILENAME
            )
            self._skills[name] = {
                "meta": meta,
                "body": body,
                "skill_dir": skill_dir.resolve(),
                "support_files": support,
            }
        return skipped

    def build_skills_prompt(self) -> str:
        """Level 1 prompt snippet: compact metadata only (no skill bodies)."""
        lines = ["=== Available Skills ==="]
        for name, entry in self._skills.items():
            meta = entry["meta"]
            line = f"- {name}: {meta['description']}"
            if meta.get("when_to_use"):
                line += f" | when_to_use: {meta['when_to_use']}"
            lines.append(line)
        lines.append("Call load_skill(name) only when the user request matches a skill.")
        return "\n".join(lines)

    def load_skill(self, name: str) -> str:
        """Level 2: load ONLY the selected skill body + list Level 3 support files."""
        if name not in self._skills:
            available = ", ".join(sorted(self._skills)) or "none"
            raise SkillNotFoundError(f"Skill '{name}' not found. Available skills: {available}")
        entry = self._skills[name]
        self.loaded_bodies.append(name)
        out = entry["body"]
        if entry["support_files"]:
            out += "\n\n--- Support Files Available (Tier 3) ---\n"
            out += "\n".join(f"  - {rel}" for rel in entry["support_files"])
        return out

    def read_support_file(self, name: str, rel_path: str) -> str:
        """Level 3: read one referenced support file strictly inside the skill folder."""
        if name not in self._skills:
            raise SkillNotFoundError(f"Skill '{name}' not found.")
        skill_dir: Path = self._skills[name]["skill_dir"]
        target = (skill_dir / rel_path).resolve()
        if not target.is_relative_to(skill_dir) or not target.is_file():
            raise PermissionError(f"Support file blocked or missing: {rel_path}")
        return target.read_text(encoding="utf-8")

    def full_bodies_chars(self) -> int:
        return sum(len(v["body"]) for v in self._skills.values())


def tool_load_skill(registry: SkillRegistry, name: str) -> str:
    """Agent-facing tool wrapper returning clear recovery text on unknown skills."""
    try:
        return registry.load_skill(name)
    except SkillNotFoundError as err:
        return f"ERROR: {err}"


def _seed_demo_skills(base: Path) -> None:
    specs = [
        (
            "python_debug",
            "Debug Python tracebacks and failing assertions",
            "error, traceback, exception, bug",
            "1. Read the full traceback and failing line.\n"
            "2. Inspect variables and state mutations before the raise.\n"
            "3. Run scripts/repro_check.py if minimal reproduction is needed.\n"
            "4. Propose the smallest fix and verify edge cases.",
            {"scripts/repro_check.py": "print('repro check helper ready')\n"},
        ),
        (
            "write_tests",
            "Generate focused unit tests with edge cases",
            "test, pytest, coverage, regression",
            "1. Identify public function contracts and invariants.\n"
            "2. Start from templates/test_stub.py for consistent assertions.\n"
            "3. Cover happy path, boundary inputs and explicit error paths.",
            {"templates/test_stub.py": "def test_contract():\n    assert True\n"},
        ),
        (
            "security_audit",
            "Audit repo diffs for secrets, path traversal and unsafe shell calls",
            "security, audit, injection, traversal, permissions",
            "1. Check all file paths enforce Path.resolve().is_relative_to(root).\n"
            "2. Verify subprocess calls use argv allowlists without shell=True.\n"
            "3. Confirm API keys live in .env, never checked into config files.",
            {},
        ),
    ]
    for name, desc, when, body, extras in specs:
        folder = base / name
        folder.mkdir(parents=True)
        (folder / SKILL_FILENAME).write_text(
            f"---\nname: {name}\ndescription: {desc}\nwhen_to_use: {when}\n---\n{body}\n",
            encoding="utf-8",
        )
        for rel, content in extras.items():
            target = folder / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    # Stray folder without SKILL.md is skipped cleanly.
    (base / "notes_without_skill").mkdir()


def main() -> None:
    with TemporaryDirectory() as tmp:
        skills_dir = Path(tmp) / ".assistant" / "skills"
        skills_dir.mkdir(parents=True)
        _seed_demo_skills(skills_dir)

        registry = SkillRegistry(skills_dir)
        skipped = registry.discover()
        prompt_snippet = registry.build_skills_prompt()

        print("=== Level 1: Startup Metadata Discovery ===")
        print(prompt_snippet)
        print("Skipped non-skill folders:", skipped)
        print(
            f"Upfront prompt size: {len(prompt_snippet)} chars "
            f"(vs {registry.full_bodies_chars()} chars if all bodies loaded upfront)"
        )

        print("\n=== Level 2: On-Demand Skill Load (python_debug only) ===")
        selected = tool_load_skill(registry, "python_debug")
        print(selected)
        print("Skills whose bodies entered context:", registry.loaded_bodies)

        print("\n=== Level 3: On-Demand Support File Read ===")
        helper = registry.read_support_file("python_debug", "scripts/repro_check.py")
        print("Loaded scripts/repro_check.py ->", helper.strip())
        try:
            registry.read_support_file("python_debug", "../../secret.txt")
        except PermissionError as err:
            print("Traversal check -> BLOCKED:", err)

        print("\n=== Failure Check: Unknown Skill ===")
        missing_msg = tool_load_skill(registry, "deploy_kubernetes")
        print(missing_msg)


if __name__ == "__main__":
    main()
