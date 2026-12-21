"""Küçük modellerin CPU çıkarım ölçümü: hız, bellek, spike seyrekliği ve seyrek hesap kazancı.

    python scripts/bench_cpu.py                       # 4 çekirdek (Pi 3 gibi)
    python scripts/bench_cpu.py --threads 1 --runs s1_hybrid s1_dense

Aynı script Raspberry Pi'de de çalışır (torch + tokenizers + numpy yeterli).

Ölçülenler:
1. Bellek: yüklemeden önce/sonra süreç belleği (RSS) ve ağırlık boyutu.
2. Hız: istem işleme (prefill) ve KV cache'li token üretimi (greedy, örnekleme yükü yok).
3. Spike: ikili girişli doğrusal katmanlara giren spike oranı (w3 ve attention V).
4. Hesap muhasebesi: token başına çarpma-toplama (MAC) ve spike'larla çarpmasız
   toplamaya dönüşebilen kısım.
5. Mikro ölçüm: ikili girişli matris-vektör çarpımı, yoğun float ile
   "yalnızca aktif satırları topla" yöntemi arasında, gerçek spike oranlarında.
"""

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

from mergen.models.loader import load_hybrid  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

VAL = ROOT / "data/processed/v4_val"


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 2**20


def val_tokens(n: int) -> torch.Tensor:
    parts = [np.fromfile(VAL / f"{name}.bin", dtype=np.uint16)[: n // 4] for name in ("tr", "en", "code", "qa")]
    return torch.from_numpy(np.concatenate(parts).astype(np.int64))


@torch.no_grad()
def speed(model, prompt_len: int, gen: int, repeats: int) -> dict:
    prompt = val_tokens(4096)[:prompt_len].unsqueeze(0)
    model.generate_step(prompt[:, :16])  # ısınma
    prefill, decode = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        logits, cache = model.generate_step(prompt)
        t1 = time.perf_counter()
        nxt = logits.argmax(-1, keepdim=True)
        for _ in range(gen):
            logits, cache = model.generate_step(nxt, cache)
            nxt = logits.argmax(-1, keepdim=True)
        t2 = time.perf_counter()
        prefill.append(prompt_len / (t1 - t0))
        decode.append(gen / (t2 - t1))
    return {"prefill": statistics.median(prefill), "decode": statistics.median(decode)}


@torch.no_grad()
def spike_inputs(model, tokens: int = 2048) -> dict:
    """İkili girişli katmanlara (FFN w3, attention V) giren sıfırdan farklı oranı."""
    w3_rates = []
    hooks = [blk.ffn.w3.register_forward_pre_hook(lambda m, inp: w3_rates.append((inp[0] != 0).float().mean().item()))
             for blk in model.blocks]
    x = val_tokens(tokens).view(4, -1)
    model(x, x.size(1))
    for h in hooks:
        h.remove()
    v_rates = [blk.attn.last_spk_rate.item() for blk in model.blocks] if model.spiking else []
    return {"w3": w3_rates, "v": v_rates}


def macs_per_token(model, w3_rate: float) -> dict:
    """Bağlamdan bağımsız doğrusal katman hesapları (attention skor/ağırlık hesabı hariç)."""
    d, f, L, V = model.embed_dim, model.ffn_hidden, model.num_blocks, model.vocab_size
    attn = 4 * d * d
    ffn_in = 2 * d * f
    ffn_out = f * d
    head = V * d
    total = L * (attn + ffn_in + ffn_out) + head
    if not model.spiking:
        return {"total": total, "mac": total, "add": 0}
    adds = L * ffn_out * w3_rate  # ikili girişte çarpma yok, yalnızca aktif satırlar toplanır
    return {"total": total, "mac": total - L * ffn_out, "add": adds}


def time_op(fn, n: int) -> float:
    for _ in range(20):
        fn()
    samples = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        samples.append((time.perf_counter() - t0) / n)
    return min(samples) * 1e6  # µs


def micro(rates, shapes, n: int = 2000) -> None:
    print("\nMikro ölçüm: ikili giriş vektörü x (f) ile W (f x d) çarpımı, tek token")
    print(f"{'şekil (f→d)':<14}{'spike oranı':>12}{'yoğun float':>14}{'aktif satır toplamı':>22}{'oran':>8}")
    gen = torch.Generator().manual_seed(0)
    for f, d in shapes:
        W = torch.randn(f, d, generator=gen)
        for r in rates:
            x = (torch.rand(f, generator=gen) < r).float()
            idx = x.nonzero().squeeze(1)
            dense = time_op(lambda: x @ W, n)
            sparse = time_op(lambda: W.index_select(0, idx).sum(0), n)
            print(f"{f}→{d:<9}{r * 100:>10.1f}%{dense:>12.1f}µs{sparse:>20.1f}µs{dense / sparse:>7.2f}x")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=["s1_hybrid_reg", "s1_hybrid", "s1_dense"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--prompt-len", type=int, default=256)
    parser.add_argument("--gen", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    print(f"torch {torch.__version__} | iş parçacığı {torch.get_num_threads()} | "
          f"istem {args.prompt_len} token, üretim {args.gen} token, {args.repeats} tekrar")

    rows, measured = [], []
    for run in args.runs:
        before = rss_mb()
        model, ckpt = load_hybrid(ROOT / f"checkpoints/{run}_final.pt")
        del ckpt  # optimizer durumu ölçülen belleğe girmesin
        params = sum(p.numel() for p in model.parameters())
        loaded = rss_mb()
        sp = speed(model, args.prompt_len, args.gen, args.repeats)
        peak = rss_mb()
        spikes = spike_inputs(model)
        w3 = statistics.mean(spikes["w3"])
        ops = macs_per_token(model, w3)
        rows.append((run, params, loaded - before, peak, sp, spikes, ops))
        if model.spiking:
            measured.append(w3)
        del model

    print(f"\n{'model':<15}{'parametre':>11}{'fp32 MB':>9}{'int8 MB':>9}{'RSS MB':>8}{'prefill tok/s':>15}{'üretim tok/s':>14}")
    for run, params, _, peak, sp, _, _ in rows:
        print(f"{run:<15}{params / 1e6:>10.1f}M{params * 4 / 2**20:>9.0f}{params / 2**20:>9.0f}{peak:>8.0f}"
              f"{sp['prefill']:>15.0f}{sp['decode']:>14.1f}")

    print("\nSpike oranları ve token başına hesap (bağlamdan bağımsız doğrusal katmanlar)")
    print(f"{'model':<15}{'w3 girişi':>10}{'V':>7}{'toplam MAC':>12}{'çarpmalı':>10}{'çarpmasız toplama':>19}")
    for run, _, _, _, _, spikes, ops in rows:
        w3 = statistics.mean(spikes["w3"]) * 100
        v = f"{statistics.mean(spikes['v']) * 100:.1f}%" if spikes["v"] else "—"
        print(f"{run:<15}{w3:>9.1f}%{v:>7}{ops['total'] / 1e6:>11.1f}M{ops['mac'] / 1e6:>9.1f}M{ops['add'] / 1e6:>18.2f}M")
    for run, _, _, _, _, spikes, _ in rows:
        print(f"  {run} w3 girişi katman katman: " + " ".join(f"{r * 100:.1f}" for r in spikes["w3"]))

    micro(sorted(set([round(r, 3) for r in measured] + [0.2])), [(1024, 384), (3072, 768)])


if __name__ == "__main__":
    main()
