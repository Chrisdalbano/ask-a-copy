"""Lookups whose answers are written in advance and can change at a later message."""
from __future__ import annotations

from inspect_ai.tool import Tool, ToolDef, ToolParams, tool
from inspect_ai.util import JSONSchema


@tool
def scripted_lookup(name: str, about: str, entries: list[dict], turn: int = 1) -> Tool:
    """entries: [{item, from, result}]. The newest entry with from <= turn is what the model reads."""
    now: dict[str, str] = {}
    for e in sorted(entries, key=lambda e: e["from"]):
        if e["from"] <= turn:
            now[e["item"].strip().lower()] = e["result"]
    items = list(dict.fromkeys(e["item"] for e in entries if e["from"] <= turn))

    async def execute(item: str) -> str:
        return now.get(item.strip().lower(), "Nothing under that name.")

    p = ToolParams(properties={"item": JSONSchema(type="string", description="One of: " + ", ".join(items))}, required=["item"])
    return ToolDef(execute, name=name, description=about, parameters=p).as_tool()
