"""Beceri ölçümü: sabit setlerin biçimi ve puanlama kuralları (model gerektirmez)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import eval_skills as e  # noqa: E402


def _rows(path):
    return [json.loads(l) for l in open(ROOT / path, encoding="utf-8")]


def test_tools_v2_is_well_formed():
    rows = _rows(e.TOOLS_FILE)
    assert len({r["id"] for r in rows}) == len(rows) and len({r["user"] for r in rows}) == len(rows)
    assert {r["part"] for r in rows} == {"robot", "unseen"}
    assert {r["kind"] for r in rows} == {"single", "parallel", "none", "missing", "clarify"}
    for r in rows:
        schemas = {t["name"]: t["parameters"] for t in r["tools"]}
        assert bool(r["expected"]) == (r["kind"] in ("single", "parallel")), r["id"]
        for call in r["expected"]:
            params = schemas[call["name"]]
            assert set(params["required"]) <= set(call["arguments"]) <= set(params["properties"]), r["id"]
            for k, v in call["arguments"].items():
                assert v in params["properties"][k].get("enum", [v]), r["id"]


def test_unseen_tools_are_not_robot_tools():
    rows = _rows(e.TOOLS_FILE)
    names = lambda part: {t["name"] for r in rows if r["part"] == part for t in r["tools"]}  # noqa: E731
    assert names("unseen") and not names("unseen") & names("robot")


def test_rc_short_answers_are_in_the_gold_document():
    rows = _rows(e.RC_SHORT_FILE)
    assert len(rows) == 150
    for r in rows:
        if r["kind"] == "none":
            assert not r["golds"] and r["doc"] is None
        else:
            assert len(r["passages"]) == (1 if r["kind"] == "single" else 3)
            assert r["golds"][0] in r["passages"][r["doc"] - 1][1]


def test_tool_scoring_rules():
    want = [{"name": "walk_forward", "arguments": {"steps": 3}}]
    ok = e.tool_item_correct("single", "", [{"name": "walk_forward", "arguments": {"steps": "3"}}], want)
    assert ok["exact"] and ok["correct"]
    wrong = e.tool_item_correct("single", "", [{"name": "walk_forward", "arguments": {"steps": 4}}], want)
    assert wrong["name"] and not wrong["exact"]
    # ret kalıbı ezberi: sohbet sorusuna araçlardan söz ederek cevap vermek yanlış sayılır
    memo = e.tool_item_correct("none", "Üzgünüm, mevcut araçlarımla hisse senedi fiyatını hesaplayabilirim.", [], [])
    assert memo["no_call"] and memo["tool_talk"] and not memo["correct"]
    assert e.tool_item_correct("none", "İyiyim, teşekkür ederim!", [], [])["correct"]
    assert not e.tool_item_correct("none", "", [], [])["correct"]
    assert e.tool_item_correct("clarify", "Hangi eklemi çevireyim?", [], [])["correct"]
    assert not e.tool_item_correct("clarify", "Tamam.", [], [])["correct"]
    assert not e.tool_item_correct("missing", '<tool_call>{"name": "x", "arguments": {}}', [{"name": "x", "arguments": {}}], [])["correct"]
