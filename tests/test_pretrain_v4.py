import json
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer

from mergen.data import pretrain_v4 as pv
from mergen.data.pretrain_v4 import Source, SourceWriter, clean_text, collect, html_to_text, is_val

TOK = Path(__file__).resolve().parent.parent / "data/processed/tokenizer_bpe_v2.json"


def test_clean_text():
    assert clean_text("aﬁb\xa0c\x07d\x85") == "afib cd"


def test_html_to_text_keeps_code():
    s = "<p>Use <code>len(x)</code>:</p><pre><code>print(len([1, 2]))\n</code></pre><p>a &amp; b</p>"
    out = html_to_text(s)
    assert "`len(x)`" in out and "```\nprint(len([1, 2]))\n```" in out and "a & b" in out


def test_code_filter():
    ok = {"license": "mit", "language": "Python", "code": "x = 1\n" * 50}
    assert pv.row_code(ok)
    assert pv.row_code({**ok, "license": "gpl-3.0"}) is None
    assert pv.row_code({**ok, "language": "HTML"}) is None
    assert pv.row_code({**ok, "code": "# Auto-generated file\n" + "x = 1\n" * 50}) is None


def test_stackexchange_needs_good_answer():
    row = {"question": "<p>Q?</p>", "answers": [{"text": "<p>bad</p>", "pm_score": 0, "selected": False},
                                                 {"text": "<p>good</p>", "pm_score": 5, "selected": True}]}
    out = pv.row_stackexchange(row)
    assert out.startswith("Question:\nQ?") and "good" in out and "bad" not in out
    assert pv.row_stackexchange({"question": "q", "answers": [{"text": "x", "pm_score": 1}]}) is None


def test_arxiv_cs_only():
    row = {"title": "T", "abstract": "word " * 60, "categories": ["math.CO cs.DM"]}
    assert pv.row_arxiv(row)
    assert pv.row_arxiv({**row, "categories": ["hep-ph"]}) is None


def test_is_val_deterministic():
    docs = [f"belge {i} " * 30 for i in range(4000)]
    a = [is_val(d) for d in docs]
    assert a == [is_val(d) for d in docs] and 0 < sum(a) < 60


def _local_source(tmp_path, n=120, quota=10_000):
    files = []
    for i in range(n):
        p = tmp_path / f"doc{i}.txt"
        p.write_text(f"Belge {i}. " + "Bilgisayar bilimi algoritmalar ve veri yapıları. " * 20, encoding="utf-8")
        files.append(str(p))
    return Source("local_cs", quota, "test", kind="local"), files


@pytest.mark.skipif(not TOK.exists(), reason="tokenizer yok")
def test_collect_quota_resume_and_mix(tmp_path, monkeypatch):
    tok = Tokenizer.from_file(str(TOK))
    src, files = _local_source(tmp_path)
    out = tmp_path / "v4"
    st = collect(src, out, tok, files=files, log=lambda *_: None)
    assert st["done"] and st["train"] == 10_000
    train = np.fromfile(out / "local_cs.train.bin", dtype=np.uint16)
    assert len(train) == 10_000 and (train == tok.token_to_id("<endoftext>")).any()

    # çökme benzetimi: durumdan sonra yazılmış artık veri devam ederken kesilmeli
    state = json.loads((out / "local_cs.state.json").read_text())
    state.update(done=False, train=4_000, file_idx=5, unit=0)
    (out / "local_cs.state.json").write_text(json.dumps(state))
    w = SourceWriter(out, "local_cs", 10_000)
    assert (out / "local_cs.train.bin").stat().st_size == 4_000 * 2 and w.remaining() == 6_000
    st = collect(src, out, tok, files=files, log=lambda *_: None)
    assert st["train"] == 10_000

    monkeypatch.setattr(pv, "SOURCES", {"local_cs": src})
    m = pv.mix(out, tmp_path / "train.bin", tmp_path / "val.bin", log=lambda *_: None)
    assert m["train_tokens"] == 10_000
    assert (tmp_path / "train.bin").stat().st_size == 20_000
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8"))["sources"]["local_cs"]["share"] == 1.0
