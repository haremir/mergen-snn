"""Hibrit model v2: başlangıç kaybı, dense kontrol, KV cache, accumulation, sohbet formatı."""

import math
from pathlib import Path

import numpy as np
import pytest
import snntorch as snn
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from mergen.data.chat_format import build_prompt, encode_prompt, end_token_id
from mergen.data.val_sets import classify
from mergen.models.hybrid_lif_attn import HybridLIFTransformerLM
from mergen.models.hybrid_lif_attn_v2 import (
    HybridLIFTransformerV2, HybridSelfAttentionV2, build_rope_cache, leaky_integrate, spike,
)
from mergen.models.loader import load_hybrid
from mergen.training.lm_trainer import train_epoch_lm

VOCAB = 16384


def small_v2(**kwargs):
    args = dict(vocab_size=VOCAB, embed_dim=96, num_blocks=2, num_heads=4, ffn_hidden=192, max_seq=64)
    args.update(kwargs)
    return HybridLIFTransformerV2(**args)


@pytest.mark.parametrize("factory", [
    lambda: small_v2(),
    lambda: small_v2(spiking=False),
    lambda: HybridLIFTransformerLM(VOCAB, 96, 2, 4, 192, 64),
])
def test_initial_loss_is_near_uniform(factory):
    """İlk kayıp ln(vocab) civarında olmalı; v2'de bu 668'e çıkmıştı."""
    torch.manual_seed(0)
    tokens = torch.randint(0, VOCAB, (2, 33))
    with torch.no_grad():
        logits, _ = factory()(tokens[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), tokens[:, 1:].reshape(-1)).item()
    assert abs(loss - math.log(VOCAB)) < 0.5


def test_dense_control_has_same_parameter_count():
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(small_v2()) == count(small_v2(spiking=False))


@pytest.mark.parametrize("spiking, membrane_beta", [(True, 0.0), (True, 0.5), (False, 0.0)])
def test_kv_cache_matches_full_forward(spiking, membrane_beta):
    torch.manual_seed(1)
    model = small_v2(spiking=spiking, membrane_beta=membrane_beta).eval()
    ids = torch.randint(0, VOCAB, (1, 20))
    with torch.no_grad():
        full, _ = model(ids)
        step, cache = model.generate_step(ids[:, :12])
        assert torch.allclose(step, full[:, 11], atol=1e-5)
        for t in range(12, 20):
            step, cache = model.generate_step(ids[:, t:t + 1], cache)
            assert torch.allclose(step, full[:, t], atol=1e-5)


def test_fast_spike_matches_snntorch():
    torch.manual_seed(5)
    x = torch.randn(64, 16)
    results = []
    for fn in (lambda v: snn.Leaky(beta=0.9, threshold=0.5)(v, torch.zeros_like(v))[0],
               lambda v: spike(v, torch.tensor(0.5))):
        inp = x.clone().requires_grad_()
        out = fn(inp)
        (out * x).sum().backward()
        results.append((out.detach(), inp.grad))
    assert torch.equal(results[0][0], results[1][0])
    assert torch.allclose(results[0][1], results[1][1], atol=1e-5)


def test_parallel_membrane_matches_step_by_step():
    torch.manual_seed(3)
    x = torch.randn(2, 70, 5)
    parallel, last = leaky_integrate(x, 0.5)
    state, steps = torch.zeros(2, 1, 5), []
    for t in range(x.size(1)):
        state = 0.5 * state + x[:, t:t + 1]
        steps.append(state)
    assert torch.allclose(parallel, torch.cat(steps, dim=1), atol=1e-5)
    assert torch.allclose(last, state, atol=1e-5)


def test_membrane_carries_information_across_tokens():
    """Zar açıkken önceki token, sonraki konumun spike'ını değiştirebilmeli."""
    torch.manual_seed(4)
    layer = HybridSelfAttentionV2(32, 4, threshold=0.5, membrane_beta=0.5).eval()
    x = torch.randn(1, 8, 32)
    changed = x.clone()
    changed[:, 0] += 10.0
    cos, sin = build_rope_cache(8, 8)
    spikes = []
    for inp in (x, changed):
        _, _, present = layer(inp, {"v": layer.lif_v.init_leaky()}, cos, sin, use_cache=True)
        spikes.append(present[1][:, :, 1])
    assert not torch.equal(spikes[0], spikes[1])


def test_chat_history_drops_oldest_turns_first():
    class WordTokenizer:
        def encode(self, text):
            return type("E", (), {"ids": text.replace(">", "> ").split()})()

    history = [("eski", "bir"), ("yeni", "iki")]
    full = encode_prompt(WordTokenizer(), "soru", system="s", history=history)
    cut = encode_prompt(WordTokenizer(), "soru", system="s", history=history, max_len=len(full) - 1)
    assert "yeni" in " ".join(cut) and "eski" not in " ".join(cut)


def test_grad_accumulation_equals_big_batch():
    """4 mikro batch x 2 dizi, tek 8 dizilik batch ile aynı ağırlıkları vermeli."""
    torch.manual_seed(2)
    base = small_v2(spiking=False)
    data = torch.randint(0, VOCAB, (8, 17))
    results = []
    for batch, accum in ((8, 1), (2, 4)):
        model = small_v2(spiking=False)
        model.load_state_dict(base.state_dict())
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        loader = DataLoader(TensorDataset(data[:, :-1], data[:, 1:]), batch_size=batch)
        out = train_epoch_lm(model, loader, optimizer, torch.device("cpu"), num_steps=16,
                             log_every=0, patience_steps=0, clip_grad_norm=None, grad_accum=accum)
        assert out[-1] == 1  # tek optimizer adımı
        results.append(model.embed.weight.detach().clone())
    assert torch.allclose(results[0], results[1], atol=1e-5)


def test_loader_rebuilds_dense_checkpoint(tmp_path):
    model = small_v2(spiking=False)
    path = tmp_path / "m.pt"
    torch.save({"model_state_dict": model.state_dict(), "num_heads": 4, "max_seq": 64, "spiking": False}, path)
    loaded, _ = load_hybrid(path)
    assert loaded.spiking is False and loaded.max_seq == 64


def test_chat_format_tokens_exist_in_tokenizer():
    path = Path(__file__).resolve().parent.parent / "data/processed/tokenizer_bpe_v2.json"
    if not path.exists():
        pytest.skip("tokenizer yok")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path))
    ids = tok.encode(build_prompt("merhaba")).ids
    for special in ("<system>", "<user>", "<assistant>"):
        assert tok.token_to_id(special) in ids
    assert ids.count(end_token_id(tok)) == 2


def test_domain_classifier():
    assert classify("Bilgisayar ağlarında yönlendirme işlemi şöyle çalışır.") == "tr"
    assert classify("import os\ndef f(x):\n    return x\n") == "code"
    assert classify("the cat and the dog and the bird saw the man near the house and the car") == "en"


def test_spike_rates_are_returned_per_site():
    x = torch.randint(0, VOCAB, (2, 16))
    _, _, rates = small_v2()(x, return_spike_rates=True)
    assert len(rates) == 2 * 3 and rates[0].shape == (96,) and rates[1].shape == (192,)
    assert small_v2(spiking=False)(x, return_spike_rates=True)[2] == []
    assert len(small_v2()(x)) == 2  # varsayılan çıktı değişmedi


def test_spike_penalty_raises_low_firing_rate():
    from mergen.training.lm_trainer import spike_penalty
    torch.manual_seed(0)
    model = small_v2(threshold=2.0)  # yüksek eşik: başta çok az ateşleme
    x = torch.randint(0, VOCAB, (4, 32))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    start = None
    for _ in range(30):
        _, rate, rates = model(x, return_spike_rates=True)
        start = rate.item() if start is None else start
        loss = spike_penalty(rates, weight=1.0, target=0.2, min_rate=0.05, dead_weight=1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert model(x)[1].item() > start + 0.05


def test_trainer_applies_spike_penalty():
    data = TensorDataset(torch.randint(0, VOCAB, (4, 16)), torch.randint(0, VOCAB, (4, 16)))

    def run(weight):
        torch.manual_seed(0)
        model = small_v2()
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        return train_epoch_lm(model, DataLoader(data, batch_size=2), opt, torch.device("cpu"), num_steps=16,
                              spike_reg_weight=weight, target_spike=0.9, log_every=1000)[0]

    assert run(5.0) > run(0.0) + 0.1  # ceza kayba eklendi
