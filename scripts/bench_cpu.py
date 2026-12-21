"""Küçük modellerin CPU çıkarım ölçümü: hız, bellek, spike seyrekliği ve seyrek hesap kazancı.

    python scripts/bench_cpu.py                       # 4 çekirdek (Pi 3 gibi)
    python scripts/bench_cpu.py --threads 1 --runs s1_hybrid s1_dense

Aynı script Raspberry Pi'de de çalışır (torch + tokenizers + numpy yeterli).

Ölçülenler:
1. Bellek: yüklemeden önce/sonra süreç belleği (RSS) ve ağırlık boyutu.
2. Hız: istem işleme (prefill) ve KV cache'li token üretimi (greedy, örnekleme yükü yok).
3. Spike: girişi spike olan (eşiğin tamsayı katı) her doğrusal katmanın sıfırdan farklı giriş oranı.
4. Hesap muhasebesi: token başına çarpma-toplama (MAC); girişi spike olan katmanlarda
   yalnız aktif girişlerin ağırlık satırları toplanır (çarpmasız / küçük tamsayılı).
5. Mikro ölçüm: spike girişli matris-vektör çarpımı, yoğun float ile "yalnızca aktif
   satırları topla" yöntemi arasında, ölçülen ve seçilen aktiflik oranlarında.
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

from mergen.models.loader import load_model  # noqa: E402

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
def linear_inputs(model, tokens: int = 2048) -> list:
    """Her doğrusal katman için (ad, giriş, çıkış, spike girişli mi, sıfırdan farklı giriş oranı)."""
    th = float(model.threshold)
    stats = {}

    def hook(name):
        def fn(module, inp):
            x = inp[0].float()
            scaled = x / th
            is_spike = bool(torch.equal(scaled, scaled.round())) or bool(torch.equal(x, x.round()))
            stats[name] = (module.in_features, module.out_features, is_spike and model.spiking, (x != 0).float().mean().item())
        return fn

    hooks = [m.register_forward_pre_hook(hook(n)) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    x = val_tokens(tokens).view(4, -1)
    model(x)
    for h in hooks:
        h.remove()
    return [(name, *vals) for name, vals in stats.items()]


def macs_per_token(layers: list) -> dict:
    """Bağlamdan bağımsız doğrusal katman hesapları (attention skor/ağırlık hesabı hariç)."""
    total = sum(fin * fout for _, fin, fout, _, _ in layers)
    spike_layers = [(fin * fout, rate) for _, fin, fout, is_spike, rate in layers if is_spike]
    spike_total = sum(m for m, _ in spike_layers)
    return {"total": total, "mac": total - spike_total, "spike_total": spike_total,
            "add": sum(m * r for m, r in spike_layers)}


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
    """Girişin aktif kısmı küçük tamsayı (spike sayısı); seyrek yol aktif satırları sayıyla tartıp toplar."""
    print("\nMikro ölçüm: spike giriş vektörü x (f) ile W (f x d) çarpımı, tek token")
    print(f"{'şekil (f→d)':<14}{'spike oranı':>12}{'yoğun float':>14}{'aktif satır toplamı':>22}{'oran':>8}")
    gen = torch.Generator().manual_seed(0)
    for f, d in shapes:
        W = torch.randn(f, d, generator=gen)
        for r in rates:
            x = (torch.rand(f, generator=gen) < r).float() * torch.randint(1, 4, (f,), generator=gen).float()
            idx = x.nonzero().squeeze(1)
            vals = x[idx].unsqueeze(1)
            dense = time_op(lambda: x @ W, n)
            sparse = time_op(lambda: (W.index_select(0, idx) * vals).sum(0), n)
            print(f"{f}→{d:<9}{r * 100:>10.1f}%{dense:>12.1f}µs{sparse:>20.1f}µs{dense / sparse:>7.2f}x")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=["s1_hybrid_reg", "s1_hybrid", "s1_dense"],
                        help="checkpoints/<ad>_final.pt veya doğrudan dosya yolu")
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
        path = Path(run) if run.endswith(".pt") else ROOT / f"checkpoints/{run}_final.pt"
        run = path.stem.removesuffix("_final")
        model, ckpt = load_model(path)
        del ckpt  # optimizer durumu ölçülen belleğe girmesin
        params = sum(p.numel() for p in model.parameters())
        loaded = rss_mb()
        sp = speed(model, args.prompt_len, args.gen, args.repeats)
        peak = rss_mb()
        layers = linear_inputs(model)
        ops = macs_per_token(layers)
        rows.append((run, params, loaded - before, peak, sp, layers, ops))
        if ops["spike_total"]:
            measured.append(ops["add"] / ops["spike_total"])
        del model

    print(f"\n{'model':<15}{'parametre':>11}{'fp32 MB':>9}{'int8 MB':>9}{'RSS MB':>8}{'prefill tok/s':>15}{'üretim tok/s':>14}")
    for run, params, _, peak, sp, _, _ in rows:
        print(f"{run:<15}{params / 1e6:>10.1f}M{params * 4 / 2**20:>9.0f}{params / 2**20:>9.0f}{peak:>8.0f}"
              f"{sp['prefill']:>15.0f}{sp['decode']:>14.1f}")

    print("\nToken başına hesap (bağlamdan bağımsız doğrusal katmanlar)")
    print(f"{'model':<15}{'toplam MAC':>12}{'spike girişli':>15}{'ort. aktiflik':>15}{'kalan çarpmalı':>16}{'aktif satır toplamı':>21}")
    for run, _, _, _, _, layers, ops in rows:
        share = ops["spike_total"] / ops["total"]
        act = f"{ops['add'] / ops['spike_total'] * 100:.1f}%" if ops["spike_total"] else "—"
        print(f"{run:<15}{ops['total'] / 1e6:>11.1f}M{share * 100:>14.0f}%{act:>15}{ops['mac'] / 1e6:>15.1f}M{ops['add'] / 1e6:>20.2f}M")
    for run, _, _, _, _, layers, _ in rows:
        spiky = [(n, r) for n, _, _, s_, r in layers if s_]
        if spiky:
            print(f"  {run} aktiflik: " + " ".join(f"{n.replace('blocks.', 'b')}={r * 100:.0f}" for n, r in spiky))

    micro(sorted(set([round(r, 3) for r in measured] + [0.05, 0.2, 0.4, 0.7])), [(1024, 384), (3072, 768)])


if __name__ == "__main__":
    main()
