"""Mergen modeli: spike düzenleri ve seviyeleri, başlangıç kaybı, dense kontrol, KV cache, yükleyici, düzenleyici."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from mergen.data.chat_format import build_prompt, encode_prompt, end_token_id
from mergen.models.mergen_lm import MergenLM, SpikeNeuron, leaky_integrate, multi_spike, spike
from mergen.models.loader import load_model
from mergen.training.lm_trainer import train_epoch_lm

VOCAB = 16384


def small_v2(**kwargs):
    args = dict(vocab_size=VOCAB, embed_dim=96, num_blocks=2, num_heads=4, ffn_hidden=192, max_seq=64)
    args.update(kwargs)
    return MergenLM(**args)


SPIKING_VARIANTS = [
    dict(spike_mode="inputs"),
    dict(spike_mode="inputs", spike_levels=4, spike_signed=True, membrane_beta=0.5),
    dict(spike_mode="inputs", spike_levels=32, spike_signed=True, membrane_beta=0.5),
    dict(spike_mode="v_ffn", membrane_beta=0.5),
    dict(spike_mode="inputs", spike_levels=8, spike_signed=True, membrane_beta=0.5, dense_sites=("qk", "head")),
    dict(spike_mode="inputs", spike_levels=8, spike_signed=True, membrane_beta=0.5, membrane_reset=True),
    dict(spike_mode="inputs", spike_levels=8, spike_signed=True, membrane_beta=0.5, membrane_learnable=True),
]


@pytest.mark.parametrize("kwargs", SPIKING_VARIANTS + [dict(spiking=False)])
def test_initial_loss_is_near_uniform(kwargs):
    """İlk kayıp ln(vocab) civarında olmalı; v2'de bu 668'e çıkmıştı."""
    torch.manual_seed(0)
    tokens = torch.randint(0, VOCAB, (2, 33))
    with torch.no_grad():
        logits, _ = small_v2(**kwargs)(tokens[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), tokens[:, 1:].reshape(-1)).item()
    assert abs(loss - math.log(VOCAB)) < 0.5


@pytest.mark.parametrize("kwargs", SPIKING_VARIANTS)
def test_dense_control_has_same_parameter_count(kwargs):
    """Öğrenilebilir β'nın nöron başına tek skaleri hariç parametreler aynı olmalı."""
    count = lambda m: sum(p.numel() for n, p in m.named_parameters() if not n.endswith("beta_logit"))
    assert count(small_v2(**kwargs)) == count(small_v2(spiking=False))


@pytest.mark.parametrize("kwargs", SPIKING_VARIANTS + [dict(spiking=False)])
def test_kv_cache_matches_full_forward(kwargs):
    torch.manual_seed(1)
    model = small_v2(**kwargs).eval()
    ids = torch.randint(0, VOCAB, (1, 20))
    with torch.no_grad():
        full, _ = model(ids)
        step, cache = model.generate_step(ids[:, :12])
        assert torch.allclose(step, full[:, 11], atol=1e-5)
        for t in range(12, 20):
            step, cache = model.generate_step(ids[:, t:t + 1], cache)
            assert torch.allclose(step, full[:, t], atol=1e-5)


def test_binary_spike_value_and_surrogate_gradient():
    """snntorch Leaky (atan, alpha=2) ile aynı: basamak ileri, 1/(1+(pi*x)^2) geri."""
    u = torch.tensor([-1.0, 0.3, 0.5, 0.7, 2.0], requires_grad=True)
    out = spike(u, torch.tensor(0.5))
    out.sum().backward()
    assert out.tolist() == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert torch.allclose(u.grad, 1 / (1 + (math.pi * (u.detach() - 0.5)) ** 2))


def test_multi_level_spike_counts():
    u = torch.tensor([-1.3, -0.2, 0.2, 0.6, 1.1, 5.0])
    th = torch.tensor(0.5)
    assert multi_spike(u, th, 4, True).tolist() == [-2, 0, 0, 1, 2, 4]
    assert multi_spike(u, th, 4, False).tolist() == [0, 0, 0, 1, 2, 4]
    assert multi_spike(u, th, 1, True).tolist() == [-1, 0, 0, 1, 1, 1]


def test_single_level_matches_binary_spike_gradient():
    torch.manual_seed(5)
    x = torch.randn(64, 16)
    grads = []
    for fn in (lambda v: spike(v, torch.tensor(0.5)), lambda v: multi_spike(v, torch.tensor(0.5), 1, False)):
        inp = x.clone().requires_grad_()
        (fn(inp) * x).sum().backward()
        grads.append(inp.grad)
    assert torch.allclose(grads[0], grads[1])


@pytest.mark.parametrize("levels, signed", [(1, False), (4, True), (32, True)])
def test_every_linear_input_is_spikes_in_inputs_mode(levels, signed):
    """Spike-driven: tüm doğrusal katmanların girişi eşik × tamsayı ve |değer| <= S."""
    torch.manual_seed(6)
    model = small_v2(spike_levels=levels, spike_signed=signed, membrane_beta=0.5).eval()
    seen = []

    def check(module, inp):
        counts = inp[0] / 0.5
        seen.append(bool(torch.equal(counts, counts.round())) and counts.abs().max().item() <= levels
                     and (signed or counts.min().item() >= 0))

    hooks = [m.register_forward_pre_hook(check) for m in model.modules() if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        model(torch.randint(0, VOCAB, (2, 24)))
    for h in hooks:
        h.remove()
    assert len(seen) == 2 * 7 + 1 and all(seen)  # blok başına 7 doğrusal katman + çıkış


@pytest.mark.parametrize("dense_sites, dense_linears", [
    (("head",), {"lm_head"}),
    (("qk",), {"wq", "wk"}),
    (("v", "attn_out"), {"wv", "wo"}),
    (("ffn_in", "ffn_mid"), {"w1", "w2", "w3"}),
])
def test_dense_sites_keep_chosen_linear_inputs_float(dense_sites, dense_linears):
    """Ablasyon: seçilen yerlerin girişi float kalır, geri kalan hepsi spike."""
    torch.manual_seed(6)
    model = small_v2(spike_levels=8, spike_signed=True, membrane_beta=0.5, dense_sites=dense_sites).eval()
    spiky = {}

    def check(name):
        def hook(module, inp):
            counts = inp[0] / 0.5
            spiky[name] = bool(torch.equal(counts, counts.round()))
        return hook

    hooks = [m.register_forward_pre_hook(check(n)) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        model(torch.randint(0, VOCAB, (2, 24)))
    for h in hooks:
        h.remove()
    assert len(spiky) == 2 * 7 + 1
    for name, is_spike in spiky.items():
        assert is_spike == (name.split(".")[-1] not in dense_linears), name


def test_dense_sites_are_validated():
    with pytest.raises(ValueError):
        small_v2(dense_sites=("lm_head",))
    with pytest.raises(ValueError):
        small_v2(spike_mode="v_ffn", dense_sites=("head",))


def test_parallel_membrane_matches_step_by_step():
    torch.manual_seed(3)
    x = torch.randn(2, 70, 5)
    parallel, last = leaky_integrate(x, 0.5)
    resumed, _ = leaky_integrate(x[:, 30:], 0.5, parallel[:, 29:30])  # zardan devam, çok token
    assert torch.allclose(resumed, parallel[:, 30:], atol=1e-5)
    state, steps = torch.zeros(2, 1, 5), []
    for t in range(x.size(1)):
        state = 0.5 * state + x[:, t:t + 1]
        steps.append(state)
    assert torch.allclose(parallel, torch.cat(steps, dim=1), atol=1e-5)
    assert torch.allclose(last, state, atol=1e-5)


def test_membrane_carries_information_across_tokens():
    """Zar açıkken önceki token, sonraki konumun spike'ını değiştirebilmeli."""
    torch.manual_seed(4)
    neuron = SpikeNeuron(levels=4, signed=True, membrane_beta=0.5)
    x = torch.randn(1, 8, 32)
    changed = x.clone()
    changed[:, 0] += 10.0
    assert not torch.equal(neuron(x)[0][:, 1], neuron(changed)[0][:, 1])
    assert torch.equal(SpikeNeuron(membrane_beta=0.0)(x)[0][:, 1], SpikeNeuron(membrane_beta=0.0)(changed)[0][:, 1])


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
    loaded, _ = load_model(path)
    assert loaded.spiking is False and loaded.max_seq == 64


def test_reset_membrane_subtracts_fired_spikes():
    """Yumuşak sıfırlama: ateşlenen spike × eşik zardan düşülür, sonra β ile sızar."""
    neuron = SpikeNeuron(levels=2, signed=False, threshold=1.0, membrane_beta=0.5, membrane_reset=True,
                         scale_output=False)
    x = torch.tensor([[[2.5], [0.0], [0.0], [1.0]]])
    s, last = neuron(x)
    # u: 2,5 → 2 spike, kalan 0,5; 0,25 → 0; 0,125 → 0; 1,0625 → 1 spike, kalan 0,0625
    assert s.flatten().tolist() == [2.0, 0.0, 0.0, 1.0]
    assert torch.allclose(last.flatten(), torch.tensor([0.0625]))
    no_reset, _ = SpikeNeuron(levels=2, threshold=1.0, membrane_beta=0.5, scale_output=False)(x)
    assert no_reset.flatten().tolist() == [2.0, 1.0, 0.0, 1.0]


@pytest.mark.parametrize("learnable", [False, True])
def test_reset_membrane_matches_naive_loop_with_gradients(learnable):
    """Paralel sıfırlama yolu, sıfırlaması gradyandan ayrılmış adım adım döngüyle aynı çıktı ve gradyanı verir."""
    torch.manual_seed(5)
    neuron = SpikeNeuron(levels=4, signed=True, threshold=0.5, membrane_beta=0.6, membrane_reset=True,
                         membrane_learnable=learnable)
    x1 = (torch.randn(2, 40, 6) * 2).requires_grad_()
    x2 = x1.detach().clone().requires_grad_()
    s1, last1 = neuron(x1)
    beta, carry, outs = neuron.beta, torch.zeros(2, 1, 6), []
    for t in range(x2.size(1)):
        u_t = beta * carry + x2[:, t:t + 1]
        s_t = neuron._fire(u_t)
        carry = u_t - s_t.detach() * neuron.threshold
        outs.append(s_t * neuron.threshold)
    s2 = torch.cat(outs, dim=1)
    assert torch.allclose(s1, s2) and torch.allclose(last1, carry, atol=1e-5)
    w = torch.randn_like(s1)
    g1 = torch.autograd.grad((s1 * w).sum(), x1)[0]
    g2 = torch.autograd.grad((s2 * w).sum(), x2)[0]
    assert torch.allclose(g1, g2, atol=1e-4)


def test_learnable_beta_gets_gradient_and_validates():
    neuron = SpikeNeuron(levels=4, signed=True, membrane_beta=0.5, membrane_learnable=True)
    assert abs(float(neuron.beta) - 0.5) < 1e-6
    out, _ = neuron(torch.randn(2, 16, 8) * 2)
    out.sum().backward()
    assert neuron.beta_logit.grad is not None and neuron.beta_logit.grad.abs() > 0
    with pytest.raises(ValueError):
        SpikeNeuron(membrane_beta=0.0, membrane_learnable=True)
    with pytest.raises(ValueError):
        small_v2(spike_mode="v_ffn", membrane_beta=0.5, membrane_reset=True)


def test_loader_restores_spike_settings_from_arch_config(tmp_path):
    torch.manual_seed(7)
    model = small_v2(spike_levels=8, spike_signed=True, membrane_beta=0.5, dense_sites=("head",),
                     membrane_reset=True, membrane_learnable=True).eval()
    path = tmp_path / "m.pt"
    torch.save({"model_state_dict": model.state_dict(), **model.arch_config()}, path)
    loaded, _ = load_model(path)
    assert loaded.arch_config() == model.arch_config()
    ids = torch.randint(0, VOCAB, (1, 10))
    with torch.no_grad():
        assert torch.equal(loaded(ids)[0], model(ids)[0])


def test_loader_accepts_old_snntorch_checkpoint(tmp_path):
    """M09–M12 kayıtlarında spike_mode alanı yok, snntorch tamponları var."""
    model = small_v2(spike_mode="v_ffn", membrane_beta=0.5)
    state = dict(model.state_dict())
    for key in [k for k in state if k.endswith(".threshold")]:
        stem = key[: -len("threshold")]
        state.update({stem + "beta": torch.tensor(0.9), stem + "graded_spikes_factor": torch.tensor(1.0),
                      stem + "reset_mechanism_val": torch.tensor(0)})
    path = tmp_path / "old.pt"
    torch.save({"model_state_dict": state, "num_heads": 4, "max_seq": 64, "membrane_beta": 0.5}, path)
    loaded, _ = load_model(path)
    assert loaded.spike_mode == "v_ffn" and len(loaded.neurons) == 2 * 3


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


def test_spike_rates_are_returned_per_site():
    x = torch.randint(0, VOCAB, (2, 16))
    _, _, rates = small_v2(spike_mode="v_ffn")(x, return_spike_rates=True)
    assert len(rates) == 2 * 3 and rates[0].shape == (96,) and rates[1].shape == (192,)
    _, _, rates = small_v2(spike_levels=4, spike_signed=True)(x, return_spike_rates=True)
    assert len(rates) == 2 * 4 + 1  # blok başına attn giriş/çıkış, ffn giriş/ara + çıkış katmanı
    assert [r.shape[0] for r in rates[:4]] == [96, 96, 96, 192]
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


def test_dead_neuron_floor_works_without_rate_target():
    """Oran hedefi kapalıyken (ağırlık 0) yalnız ölü nöron sigortası kayba eklenmeli."""
    data = TensorDataset(torch.randint(0, VOCAB, (4, 16)), torch.randint(0, VOCAB, (4, 16)))

    def run(dead_weight):
        torch.manual_seed(0)
        model = small_v2(threshold=3.0, spike_levels=4, spike_signed=True)
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        return train_epoch_lm(model, DataLoader(data, batch_size=2), opt, torch.device("cpu"), num_steps=16,
                              spike_min_rate=0.5, spike_dead_weight=dead_weight, log_every=1000)[0]

    assert run(10.0) > run(0.0) + 0.1


def test_time_checkpoint_keeps_only_newest(tmp_path):
    """Dakika bazlı kayıt (0 dk = her adım), yalnız en yeni checkpoint kalır, hafif kopya yazılmaz."""
    from mergen.training.lm_trainer import step_checkpoints
    torch.manual_seed(3)
    model = small_v2(spiking=False)
    data = torch.randint(0, VOCAB, (8, 17))
    loader = DataLoader(TensorDataset(data[:, :-1], data[:, 1:]), batch_size=2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    train_epoch_lm(model, loader, opt, torch.device("cpu"), num_steps=16, log_every=0, patience_steps=0,
                   checkpoint_dir=tmp_path, checkpoint_prefix="p", checkpoint_minutes=1e-9,
                   checkpoint_keep=1, checkpoint_weights=False)
    files = sorted(f.name for f in tmp_path.iterdir())
    assert files == ["p_step4.pt"]
    assert [f.name for f in step_checkpoints(tmp_path, "p")] == ["p_step4.pt"]
    assert torch.load(tmp_path / "p_step4.pt", weights_only=False)["step"] == 4


def test_save_atomic_leaves_old_file_on_failure(tmp_path):
    """Yazım yarıda kesilirse eski checkpoint bozulmadan kalır."""
    from mergen.training.lm_trainer import save_atomic
    path = tmp_path / "c.pt"
    save_atomic({"step": 1}, path)

    class Boom:
        def __reduce__(self):
            raise RuntimeError("kesinti")

    with pytest.raises(RuntimeError):
        save_atomic({"step": 2, "x": Boom()}, path)
    assert torch.load(path, weights_only=False)["step"] == 1


def test_sft_segments_match_whole_text_and_mask_assistant_only():
    """Segment segment token'a çevirmek bütün metinle aynı; yalnız asistan tokenları eğitilir."""
    import sys
    from tokenizers import Tokenizer
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from prepare_sft_data import encode_sample
    from mergen.data.chat_format import TOOL_CALL, render_tool_dialogue
    tok = Tokenizer.from_file(str(Path(__file__).resolve().parent.parent / "data/processed/tokenizer_bpe_v2.json"))
    tool_row = {"system": "Sen Mergen'sin.", "tools": [{"name": "led", "parameters": {}}],
                "messages": [{"role": "user", "content": "Işığı yak"},
                             {"role": "assistant", "tool_calls": [{"name": "led", "arguments": {"on": True}}]},
                             {"role": "tool", "name": "led", "content": "{\"ok\": true}"},
                             {"role": "assistant", "content": "Işık yandı."}]}
    chat_row = {"system": "S", "user": "ikinci soru", "assistant": "ikinci cevap", "history": [["bir", "cevap bir"]]}
    for row, whole in [(tool_row, render_tool_dialogue(tool_row["system"], tool_row["tools"], tool_row["messages"])),
                       (chat_row, "<system>S<endoftext><user>bir<endoftext><assistant>cevap bir<endoftext>"
                                  "<user>ikinci soru<endoftext><assistant>ikinci cevap<endoftext>")]:
        ids, trained = encode_sample(tok, row)
        assert ids == tok.encode(whole).ids
        text = tok.decode([i for i, t in zip(ids, trained) if t], skip_special_tokens=False)
        assert "<user>" not in text and "<system>" not in text and "<tool_result>" not in text
        assert text.count("<endoftext>") == 2
    ids, trained = encode_sample(tok, tool_row)
    assert TOOL_CALL in tok.decode([i for i, t in zip(ids, trained) if t], skip_special_tokens=False)


def test_decoded_model_output_keeps_tool_call_marker():
    """Üretilen id'ler çözülürken <tool_call> korunmalı; yoksa parse_tool_calls hiçbir çağrı bulamaz."""
    from tokenizers import Tokenizer
    from mergen.data.chat_format import TOOL_CALL, parse_tool_calls
    tok = Tokenizer.from_file(str(Path(__file__).resolve().parent.parent / "data/processed/tokenizer_bpe_v2.json"))
    ids = tok.encode(TOOL_CALL + '{"name": "led", "arguments": {"on": true}}').ids
    assert tok.token_to_id(TOOL_CALL) in ids
    assert parse_tool_calls(tok.decode(ids, skip_special_tokens=False)) == [{"name": "led", "arguments": {"on": True}}]
    assert parse_tool_calls(tok.decode(ids)) == []  # varsayılan çözme işareti siler (2027-01-01 hatası)


def test_generate_bpe_feeds_whole_prompt_on_first_step():
    """İlk adımda istemin tamamı modele verilmeli (boş cache'te yalnız son token veriliyordu)."""
    import sys
    from tokenizers import Tokenizer
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from generate import generate_bpe
    tok = Tokenizer.from_file(str(Path(__file__).resolve().parent.parent / "data/processed/tokenizer_bpe_v2.json"))
    model = small_v2(max_seq=256)
    seen = []
    step = model.generate_step
    model.generate_step = lambda ids, cache=None: (seen.append(ids.shape[1]), step(ids, cache))[1]
    prompt = "Merhaba, bu bir deneme istemidir."
    generate_bpe(model, prompt, tok, torch.device("cpu"), max_new_tokens=3, block_size=256)
    assert seen[0] == len(tok.encode(prompt).ids) and all(n == 1 for n in seen[1:])
