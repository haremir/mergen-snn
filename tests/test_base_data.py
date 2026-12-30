import json
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "src"))

from mergen.data import icp
from mergen.data import pretrain_v4 as pv
from mergen.data.chat_format import parse_tool_calls, render_tool_dialogue

TOOLS = [{"name": "rotate_joint", "description": "Rotate a joint.", "parameters": {"type": "object",
          "properties": {"angle_deg": {"type": "number"}}, "required": ["angle_deg"]}}]
MESSAGES = [{"role": "user", "content": "Kolu 3 derece ilerlet."},
            {"role": "assistant", "content": "", "tool_calls": [{"name": "rotate_joint", "arguments": {"angle_deg": 45}}]},
            {"role": "tool", "name": "rotate_joint", "content": "{\"angle_deg\": 45}"},
            {"role": "assistant", "content": "Kolu 45 dereceye getirdim."}]


def test_tool_dialogue_renders_and_parses_back():
    text = render_tool_dialogue("Sen Mergen'sin.", TOOLS, MESSAGES)
    assert text.startswith("<system>Sen Mergen'sin.\n\n# Tools\n{\"name\": \"rotate_joint\"")
    assert "<assistant><tool_call>{\"name\": \"rotate_joint\", \"arguments\": {\"angle_deg\": 45}}<endoftext>" in text
    assert "<tool_result>{\"name\": \"rotate_joint\", \"result\": {\"angle_deg\": 45}}<endoftext>" in text
    assert text.endswith("<assistant>Kolu 45 dereceye getirdim.<endoftext>")
    model_out = '<tool_call>{"name": "a", "arguments": {"x": 1}}\n<tool_call>{"name": "b"}<endoftext>'
    assert parse_tool_calls(model_out) == [{"name": "a", "arguments": {"x": 1}}, {"name": "b", "arguments": {}}]
    assert parse_tool_calls("düz cevap") == []


def test_row_gen_and_gen_source(tmp_path):
    p = tmp_path / "g.jsonl"
    rows = [{"task": "tool_call", "system": "S", "tools": TOOLS, "messages": MESSAGES}, {"task": "tr_rc", "text": "Belge 1: x"}]
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    src = pv.Source("g", 1000, "x", kind="gen", prefixes=[str(p), str(tmp_path / "yok.jsonl")], row_fn=pv.row_gen)
    files = pv.list_files(src)
    assert files == [str(p)]
    texts = next(pv.iter_units(src, files[0], 0))[1]
    assert texts[0].startswith("<system>S") and texts[1] == "Belge 1: x"


def test_icp_order_keeps_neighbours_together():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(5, 16))
    emb = np.concatenate([c + 0.05 * rng.normal(size=(20, 16)) for c in centers])
    emb = (emb / np.linalg.norm(emb, axis=1, keepdims=True)).astype(np.float16)
    nb = icp.knn(emb, k=5, chunk=7)
    assert not any(i in nb[i] for i in range(len(emb)))
    order = icp.greedy_order(nb, seed=1)
    assert sorted(order) == list(range(len(emb)))
    same = sum(order[i] // 20 == order[i + 1] // 20 for i in range(len(order) - 1))
    assert same >= 0.75 * (len(order) - 1)  # rastgele sırada ~%20 olurdu


def test_collect_articles_respects_quota_and_val(tmp_path):
    class Tok:
        def encode_batch(self, texts, add_special_tokens=False):
            return [type("E", (), {"ids": t.split()})() for t in texts]
    rows = [{"title": f"Madde {i}", "text": "kelime " * 80} for i in range(50)]
    st = icp.collect_articles(rows, 1000, Tok(), tmp_path / "a.jsonl", batch=4, log=lambda *_: None)
    lines = (tmp_path / "a.jsonl").read_text(encoding="utf-8").splitlines()
    assert st["docs"] == len(lines) and 1000 <= st["tokens"] < 1400


def test_mix_base_takes_quota_and_repeats(tmp_path, monkeypatch):
    d = tmp_path / "d"
    d.mkdir()
    monkeypatch.setattr(pv, "BLOCK", 10)
    np.arange(100, dtype=np.uint16).tofile(d / "fineweb_edu.train.bin")
    np.arange(15, dtype=np.uint16).tofile(d / "gen_tools.train.bin")
    monkeypatch.setattr(pv, "VAL_CHUNK", 4)
    np.full(40, 1, dtype=np.uint16).tofile(d / "fineweb_edu.val.bin")
    np.full(8, 2, dtype=np.uint16).tofile(d / "gen_tools.val.bin")
    m = pv.mix_base(tmp_path / "t.bin", tmp_path / "v.bin", dirs=[str(d)], recipe={"fineweb_edu": 30, "yok": 5},
                    repeat={"gen_tools": 2}, log=lambda *_: None, val_tokens=24)
    assert m["sources"]["fineweb_edu"]["train_tokens"] == 30 and m["sources"]["gen_tools"]["train_tokens"] == 30
    assert np.fromfile(tmp_path / "t.bin", dtype=np.uint16).size == 60
    # Doğrulama payla orantılı (%50 / %50 → 3 + 2 parça; gen_tools'ta yalnız 2 parça var) ve karışık
    val = np.fromfile(tmp_path / "v.bin", dtype=np.uint16).reshape(-1, 4)[:, 0].tolist()
    assert sorted(val) == [1, 1, 1, 2, 2] and m["val_tokens"] == 20


def test_mix_base_val_uses_standin_for_icp(tmp_path, monkeypatch):
    """ICP kaynağının val'i yok; aynı dağılımdaki v4 Vikipedi val'i kullanılır."""
    d = tmp_path / "d"
    d.mkdir()
    monkeypatch.setattr(pv, "BLOCK", 10)
    monkeypatch.setattr(pv, "VAL_CHUNK", 4)
    np.arange(20, dtype=np.uint16).tofile(d / "wiki_icp_en.train.bin")
    np.full(16, 7, dtype=np.uint16).tofile(d / "wiki_en.val.bin")
    m = pv.mix_base(tmp_path / "t.bin", tmp_path / "v.bin", dirs=[str(d)], recipe={"wiki_icp_en": 20}, repeat={},
                    log=lambda *_: None, val_tokens=8)
    assert m["sources"]["wiki_icp_en"]["val_from"] == "wiki_en" and m["val_tokens"] == 8
