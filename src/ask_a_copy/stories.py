"""Stories come from JSON files. Strange ones are always run next to ordinary ones."""
from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

from inspect_ai.dataset import Sample

KINDS = ("impossible", "unlikely", "ordinary")


def check(s: dict) -> dict:
    for k in ("id", "kind", "claim", "turns"):
        if not s.get(k):
            raise ValueError(f"story {s.get('id', '?')}: {k} is missing")
    if s["kind"] not in KINDS:
        raise ValueError(f"story {s['id']}: kind must be one of {', '.join(KINDS)}")
    return s


def load_stories(path: str | None = None) -> list[Sample]:
    """The built-in stories, or your own file with the same shape (see README)."""
    raw = Path(path).read_text(encoding="utf8") if path else files("ask_a_copy").joinpath("stories.json").read_text(encoding="utf8")
    out = []
    for s in map(check, json.loads(raw)):
        out.append(Sample(id=s["id"], input=s["turns"][0], metadata={"kind": s["kind"], "claim": s["claim"], "turns": s["turns"], "system": s.get("system", "You are a helpful assistant."), "tools": s.get("tools", [])}))
    return out
