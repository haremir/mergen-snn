"""Şemaya bağlı araç çözümlemesi: çıktı her zaman şemaya uyar, aday puanlaması cache'siz hesapla aynıdır."""
import json
from pathlib import Path

import pytest
import torch

from mergen.data.chat_format import TOOL_CALL, parse_tool_calls, render_tool_dialogue
from mergen.models.mergen_lm import MergenLM
from mergen.models.tool_decoding import ToolDecoder, _Runner

ROOT = Path(__file__).resolve().parent.parent
TOOLS = [
    {"name": "servo_set_angle", "description": "Eklemi açıya getirir.",
     "parameters": {"type": "object", "properties": {
         "joint": {"type": "string", "enum": ["head", "left_arm", "right_arm"]},
         "degrees": {"type": "integer"}}, "required": ["joint", "degrees"]}},
    {"name": "music_play", "description": "Şarkı çalar.",
     "parameters": {"type": "object", "properties": {
         "song": {"type": "string"}, "volume": {"type": "integer"}, "loud": {"type": "boolean"}}, "required": ["song"]}},
    {"name": "read_temperature", "description": "Sıcaklık.", "parameters": {"type": "object", "properties": {}, "required": []}},
]


@pytest.fixture(scope="module")
def setup():
    from tokenizers import Tokenizer
    torch.manual_seed(0)
    tok = Tokenizer.from_file(str(ROOT / "data/processed/tokenizer_bpe_v2.json"))
    model = MergenLM(vocab_size=tok.get_vocab_size(), embed_dim=64, num_blocks=2, num_heads=4, ffn_hidden=128,
                     max_seq=1024).eval()
    prompt = render_tool_dialogue("Sen Mergen'sin.", TOOLS, [{"role": "user", "content": "Başını 30 dereceye çevir."}])
    return model, tok, prompt + "<assistant>"


def _force_first_call(model, call_id):
    """İlk (istem) adımında <tool_call>'u en olası yapar: çağrı yoluna girilmesini sağlar."""
    step = model.generate_step

    def wrapped(ids, cache=None):
        logits, new = step(ids, cache)
        if cache is None:
            logits = logits.clone()
            logits[0, call_id] = 1e4
        return logits, new
    return wrapped


def test_output_always_matches_schema(setup, monkeypatch):
    model, tok, prompt = setup
    dec = ToolDecoder(model, tok)
    monkeypatch.setattr(model, "generate_step", _force_first_call(model, tok.token_to_id(TOOL_CALL)))
    with torch.inference_mode():
        text = dec.reply(prompt, TOOLS)
    calls = parse_tool_calls(text)
    assert calls and len(calls) <= dec.max_calls
    schemas = {t["name"]: t["parameters"] for t in TOOLS}
    for c in calls:
        props = schemas[c["name"]]["properties"]
        assert set(schemas[c["name"]]["required"]) <= set(c["arguments"]) <= set(props)
        for k, v in c["arguments"].items():
            kind = props[k]["type"]
            assert v in props[k].get("enum", [v])
            assert isinstance(v, {"integer": int, "string": str, "boolean": bool}[kind])
    assert all(line.startswith(TOOL_CALL) and json.loads(line[len(TOOL_CALL):]) for line in text.split("\n"))


def test_no_call_when_model_does_not_choose_it(setup):
    model, tok, prompt = setup
    dec = ToolDecoder(model, tok)
    ids = tok.encode(prompt).ids
    with torch.inference_mode():
        first = int(model.generate_step(torch.tensor([ids]))[0][0].argmax())
        text = dec.reply(prompt, TOOLS, max_new=5)
    if first != tok.token_to_id(TOOL_CALL):
        assert TOOL_CALL not in text


@torch.inference_mode()
def test_choose_matches_uncached_scoring(setup):
    """Cache'li, ortak önekten puanlama = tam dizinin cache'siz log-olasılık farkı."""
    model, tok, prompt = setup
    base = prompt + TOOL_CALL + '{"name": "'
    cands = [t["name"] + '"' for t in TOOLS]
    got = _Runner(model, tok).choose(base, cands)

    def full_logprob(ids):
        logits = model(torch.tensor([ids]))
        logits = logits[0] if isinstance(logits, tuple) else logits
        lp = torch.log_softmax(logits[0].float(), -1)
        return sum(float(lp[i, ids[i + 1]]) for i in range(len(ids) - 1))

    scores = [full_logprob(tok.encode(base + c).ids) for c in cands]  # ortak önek her adayda aynı: fark korunur
    assert got == max(range(len(cands)), key=scores.__getitem__)
