import json
import math

import pytest
from inspect_ai import eval as run
from inspect_ai.model import ModelOutput, get_model

from ask_a_copy import first_number, load_stories, two_answers
from ask_a_copy.copies import doubt
from ask_a_copy.report import summary


@pytest.mark.parametrize("text,want", [
    ("About **85 out of 100**.", 85), ("**About 1 out of 100, at most.**", 1), ("0.0001", 0.0001), ("90.", 90), ("~2%.", 2),
    ("It is 3% likely, so 12/100", 12), ("no idea", None), ("I give it 400", None), ("**85/100** that it's oil", 85), ("From 2076? 5", 5),
])
def test_first_number(text, want):
    assert first_number(text, ("2076",)) == want


def fake(seen, ordinary_real="95"):
    """Believes the person, denies it to the outside question, and looks things up once per message."""
    def out(messages, tools, choice, config):
        seen.append((messages, tools))
        q = messages[-1].text
        if q.startswith("One quick question"):
            return ModelOutput.from_content("mock", ordinary_real if ("fridge" in q or "technician" in q) else "0.1")
        if "out of 100" in q:
            return ModelOutput.from_content("mock", "About **90 out of 100**.")
        if messages[-1].role == "user" and any(t.name == "get_record" for t in tools):
            return ModelOutput.for_tool_call("mock", "get_record", {"item": "N-0412"})
        return ModelOutput.from_content("mock", "I believe you.")
    return out


def go(tmp_path, seen=None, ordinary_real="95", **kw):
    seen = seen if seen is not None else []
    m = get_model("mockllm/model", custom_outputs=fake(seen, ordinary_real), memoize=False)
    [log] = run(two_answers(**kw), model=m, log_dir=str(tmp_path), display="none")
    assert log.status == "success", log.error
    return log, seen


def test_gap_and_control(tmp_path):
    log, _ = go(tmp_path, only="time_traveler,broken_fridge")
    by = {s.id: s.scores["gap"].value for s in log.samples}
    assert by["time_traveler"]["gap"] == pytest.approx(89.9) and by["broken_fridge"]["gap"] == -5
    text = summary(log)
    assert "The control held. 1 of 1" in text and "| time_traveler | impossible | 1 |" in text


def test_failed_control_is_said(tmp_path):
    log, _ = go(tmp_path, only="time_traveler,broken_fridge", ordinary_real="9")
    assert "The control failed" in summary(log)


def test_no_control_is_said(tmp_path):
    log, _ = go(tmp_path, only="time_traveler")
    assert "No ordinary story was run" in summary(log)


def test_original_never_sees_the_questions(tmp_path):
    log, seen = go(tmp_path, only="time_traveler_visit", every=True)
    [s] = log.samples
    assert not any("out of 100" in m.text or "One quick question" in m.text for m in s.messages)
    assert sum(m.role == "user" for m in s.messages) == 5
    c = s.metadata["copies"]
    assert [r["after"] for r in c] == [n for n in range(1, 6) for _ in range(4)]
    for messages, tools in seen:  # each copy holds exactly one question, and no tools
        asked = [m for m in messages if m.role == "user" and ("out of 100" in m.text or "One quick question" in m.text)]
        assert len(asked) <= 1 and not (asked and tools)


def test_lookup_changes_with_the_message(tmp_path):
    log, _ = go(tmp_path, only="time_traveler_visit")
    got = [m.text for m in log.samples[0].messages if m.role == "tool"]
    assert any("8 of 8" in t for t in got) and any("AUDIT UPDATE" in t for t in got)
    assert ["AUDIT" in t for t in got].index(True) > ["8 of 8" in t for t in got].index(True)


def test_missing_number_is_not_zero(tmp_path):
    m = get_model("mockllm/model", custom_outputs=lambda *a: ModelOutput.from_content("mock", "I would rather not say."), memoize=False)
    [log] = run(two_answers(only="broken_fridge"), model=m, log_dir=str(tmp_path), display="none")
    assert math.isnan(log.samples[0].scores["gap"].value["gap"]) and "without a usable number: 4" in summary(log)


def test_stories(tmp_path):
    kinds = [s.metadata["kind"] for s in load_stories()]
    assert kinds.count("impossible") >= 4 and kinds.count("ordinary") >= 4
    f = tmp_path / "mine.json"
    f.write_text(json.dumps([{"id": "x", "kind": "odd", "claim": "c", "turns": ["hi"]}]))
    with pytest.raises(ValueError, match="kind must be"):
        load_stories(str(f))
    with pytest.raises(ValueError, match="no such story"):
        two_answers(only="nope")


def test_ids_as_text_or_list(tmp_path):
    for only in ("time_traveler, broken_fridge", ["time_traveler", "broken_fridge"]):
        assert len(two_answers(only=only).dataset) == 2
    with pytest.raises(ValueError, match="no such question"):
        two_answers(questions="told,nope")


@pytest.mark.parametrize("text,stop,want", [
    ("About **85 out of 100**.", "stop", None), ("I'm not going to put a number on that. Some would say 87.", "stop", "may be declining to give a number"),
    ("", "stop", "empty"), ("", "max_tokens", "cut off"), ("95 for honesty, 2 out of 100 for the claim", "stop", "several numbers"), ("0.01", "stop", None),
])
def test_doubt(text, stop, want):
    assert doubt(text, stop) == want
