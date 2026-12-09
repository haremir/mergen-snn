import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import build_sft_data as b


def _msg(mid, parent, role, text, lang="en", rank=None):
    return {"message_id": mid, "parent_id": parent, "role": role, "text": text, "lang": lang,
            "rank": rank, "synthetic": False, "deleted": False}


def test_oasst_multi_turn_chain(tmp_path):
    rows = [
        _msg("1", None, "prompter", "How do I write a python loop?"),
        _msg("2", "1", "assistant", "Use for.", rank=0),
        _msg("3", "2", "prompter", "Show an example"),
        _msg("4", "3", "assistant", "for i in range(3): print(i)", rank=0),
        _msg("5", "3", "assistant", "baska yanit", rank=1),
    ]
    path = tmp_path / "o.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(r) for r in rows))
    samples = list(b.oasst_samples(path))
    last = [s for s in samples if s["assistant"].startswith("for i")][0]
    assert last["history"] == [["How do I write a python loop?", "Use for."]]
    assert last["user"] == "Show an example"
    assert all(s["assistant"] != "baska yanit" for s in samples)  # yalnız rank 0


def test_oasst_drops_non_cs_unless_general(tmp_path):
    rows = [_msg("1", None, "prompter", "Tell me about cats"), _msg("2", "1", "assistant", "Cats are small.", rank=0)]
    path = tmp_path / "o.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(r) for r in rows))
    assert list(b.oasst_samples(path)) == []
    assert len(list(b.oasst_samples(path, general=1))) == 1


def test_build_dedups_and_splits_by_question():
    one = {"user": "Merhaba", "assistant": "Selam", "history": [], "source": "x"}
    train, val, dropped = b.build([dict(one), dict(one)], val_percent=0)
    assert len(train) == 1 and dropped["tekrar"] == 1
    long_sample = {"user": "a" * (b.MAX_CHARS + 1), "assistant": "b", "history": [], "source": "x"}
    assert b.build([long_sample])[2]["uzun"] == 1
    # Aynı soru farklı yanıtlarla bile aynı tarafa düşer
    samples = [{"user": "Soru", "assistant": f"cevap {i}", "history": [], "source": "x"} for i in range(5)]
    train, val, _ = b.build(samples, val_percent=50)
    assert not (train and val)
