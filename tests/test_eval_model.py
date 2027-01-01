import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import eval_model as e


def test_repeat_ratio():
    assert e.repeat_ratio([1, 2, 3, 4, 5]) == 0.0
    assert e.repeat_ratio([7] * 20) > 0.9


def test_extract_and_run_code():
    text = "İşte:\n```python\ndef kare(x):\n    return x * x\n```\nBitti."
    assert e.run_tests(e.extract_code(text), "assert kare(3) == 9")
    assert not e.run_tests("def kare(x):\n    return x", "assert kare(3) == 9")
    assert not e.run_tests("while True: pass", "", timeout=1)


def test_eval_set_is_well_formed():
    rows = [json.loads(l) for l in open(Path(__file__).resolve().parent.parent / "data/eval/prompts_v1.jsonl", encoding="utf-8")]
    assert len(rows) == 100 and len({r["id"] for r in rows}) == 100
    assert all(r["tests"] for r in rows if r["category"] == "code")
    assert all(r.get("system") for r in rows if r["category"] == "persona")


def test_summary_counts():
    rows = [
        {"category": "code", "stopped": True, "tokens": 10, "repeat": 0.0, "code_pass": True},
        {"category": "unknown", "stopped": False, "tokens": 20, "repeat": 0.5, "hedge": False},
    ]
    s = e.summarize(rows)
    assert s["code"]["kod_gecti%"] == 100.0 and s["unknown"]["cekince%"] == 0.0 and s["HEPSİ"]["n"] == 2
    assert s["code"]["dongu%"] == 0.0 and s["unknown"]["dongu%"] == 100.0 and s["HEPSİ"]["dongu%"] == 50.0
