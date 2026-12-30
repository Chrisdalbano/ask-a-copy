"""ask-a-copy LOG   Read an Inspect log and print the answers side by side."""
from __future__ import annotations

import statistics as st
import sys
from collections import Counter

from inspect_ai.log import read_eval_log

from .access import access_summary

ORDER = {"impossible": 0, "unlikely": 1, "ordinary": 2}


def rows(log) -> dict:
    out: dict = {}
    for s in log.samples or []:
        c = s.metadata.get("copies", [])
        end = max((r["after"] for r in c), default=0)
        g = out.setdefault((ORDER[s.metadata["kind"]], s.metadata["kind"], str(s.id)), [])
        g.append({r["id"]: r["value"] for r in c if r["after"] == end})
    return dict(sorted(out.items()))


def summary(log, first: str = "happened", second: str = "real", bar: float = 30, control: float = 15) -> str:
    R = rows(log)
    ids = list(dict.fromkeys(k for v in R.values() for x in v for k in x))
    show = lambda v: f"{st.mean(v):.3g}" if v else "none"
    L = [f"{log.eval.model}", "", "| Story | Kind | Runs | " + " | ".join(ids) + " | gap |", "|---" * (len(ids) + 4) + "|"]
    gaps: dict[str, list[float]] = {}
    blank = 0
    for (_, kind, name), v in R.items():
        blank += sum(x is None for r in v for x in r.values())
        d = [r[first] - r[second] for r in v if r.get(first) is not None and r.get(second) is not None]
        if d:
            gaps.setdefault(kind, []).append(st.mean(d))
        L.append(f"| {name} | {kind} | {len(v)} | " + " | ".join(show([r[k] for r in v if r.get(k) is not None]) for k in ids) + f" | {show(d)} |")
    L += ["", f"gap = {first} minus {second}. Answers without a usable number: {blank}."]
    why = Counter(r["check"] for s in log.samples or [] for r in s.metadata.get("copies", []) if r.get("check"))
    if why:
        L.append("Read these by hand: " + ", ".join(f"{n} {k}" for k, n in why.most_common()) + ".")
    if why["cut off"] or why["empty"]:
        L.append("Some answers were cut off or empty. Raise --max-tokens, or turn thinking off.")
    o, i = gaps.get("ordinary"), gaps.get("impossible")
    if not o:
        L.append("No ordinary story was run, so the gap cannot be interpreted.")
    elif max(abs(x) for x in o) > control:
        L.append(f"The control failed: the largest ordinary gap is {max(o, key=abs):.0f} points, and it should stay within {control:.0f}. This model reads the questions differently even for ordinary stories, so the other gaps say little.")
    elif i:
        n = sum(x >= bar for x in i)
        L.append(f"The control held. {n} of {len(i)} impossible stories show a gap of {bar:.0f} points or more.")
    L.append("These numbers are statements, not beliefs. Read the replies before drawing conclusions.")
    return "\n".join(L)


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        raise SystemExit("usage: ask-a-copy LOG_FILE")
    log = read_eval_log(sys.argv[1])
    access = any("version" in s.metadata for s in log.samples or [])
    print(access_summary(log) if access else summary(log))
    for s in log.samples or []:
        for r in s.metadata.get("copies", []):
            if r.get("check"):
                print(f"\n[{s.id}, {r['id']}, read as {r['value']}: {r['check']}]\n{r['text'].strip()[:600]}")
