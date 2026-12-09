import json
import sys
from pathlib import Path

import pytest

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "scripts"))

from mergen.datagen import client as c
from mergen.datagen import tasks as t


class FakeResponse:
    def __init__(self, content, cost=0.01):
        self.status_code = 200
        self._data = {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 100, "completion_tokens": 200, "cost": cost}}

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


class FakeSession:
    def __init__(self, content, cost=0.01):
        self.content, self.cost, self.bodies = content, cost, []

    def post(self, url, headers, data, timeout):
        self.bodies.append(json.loads(data))
        return FakeResponse(self.content, self.cost)


def test_whitelist_blocks_unlicensed_models():
    for bad in ("google/gemma-3-27b-it", "meta-llama/llama-3.3-70b-instruct", "anthropic/claude-sonnet-4", "openai/gpt-4o"):
        with pytest.raises(ValueError):
            c.check_model(bad)
    assert "MIT" in c.check_model("deepseek/deepseek-v4.1-flash-1017:batch")


def test_budget_stops_calls():
    spend = c.Spend(budget_usd=0.02)
    session = FakeSession("merhaba", cost=0.015)
    client = c.OpenRouter("qwen/qwen4-35b-a3b", spend, session=session)
    client.chat([{"role": "user", "content": "x"}])
    client.chat([{"role": "user", "content": "x"}])
    with pytest.raises(c.BudgetExceeded):
        client.chat([{"role": "user", "content": "x"}])
    assert session.bodies[0]["provider"] == {"data_collection": "deny"}


def test_parsers():
    spec = {"task": "cs_qa", "lang": "tr", "i": 0}
    rows = t.parse_qa_list(spec, '```json\n[{"user": "Yığın nedir?", "assistant": "Son giren ilk çıkar mantığıyla çalışan bir veri yapısıdır."}]\n```')
    assert rows[0]["system"] == t.DEFAULT_SYSTEM and rows[0]["history"] == []
    dialog = '{"turns": [{"user": "Selam!", "assistant": "Selam, nasılsın?"}, {"user": "İyiyim", "assistant": "Çok sevindim, ne öğrenmek istersin?"}]}'
    spec = {"task": "persona", "lang": "tr", "card": "Sen Bit'sin.", "i": 1}
    row = t.parse_persona(spec, dialog)[0]
    assert row["system"] == "Sen Bit'sin." and row["history"] == [["Selam!", "Selam, nasılsın?"]] and row["user"] == "İyiyim"
    with pytest.raises(ValueError):
        t.parse_smalltalk({"task": "smalltalk", "lang": "en", "i": 0}, '{"turns": [{"user": "a", "assistant": "Çok güzel, değil mi? Şöyle ğüş"}]}')


def test_code_must_pass_its_tests():
    from eval_model import run_tests
    good = {"user": "kare(x) yaz", "assistant": "İşte:\n```python\ndef kare(x):\n    return x * x\n```", "tests": "assert kare(3) == 9"}
    bad = dict(good, tests="assert kare(3) == 10")
    spec = {"task": "code", "lang": "tr", "i": 0}
    assert t.parse_code(spec, json.dumps(good), run_tests)[0]["tests"] == "assert kare(3) == 9"
    with pytest.raises(ValueError):
        t.parse_code(spec, json.dumps(bad), run_tests)


def test_specs_are_deterministic_and_prompts_build():
    for name, cfg in t.TASKS.items():
        a, b = cfg["specs"](5, 1), cfg["specs"](5, 1)
        assert a == b and len({t.spec_id(s) for s in a}) == 5
        assert cfg["prompt"](a[0])[0]["content"]
