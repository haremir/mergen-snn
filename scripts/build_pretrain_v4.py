"""Ön eğitim verisi v4'ü topla (5B token, lisansı temiz açık kaynaklar).

Örnekler:
  python scripts/build_pretrain_v4.py --list
  python scripts/build_pretrain_v4.py --sources wiki_tr --scale 0.001   # küçük deneme
  python scripts/build_pretrain_v4.py --sources fineweb_edu,code        # gerçek toplama
  python scripts/build_pretrain_v4.py --mix                             # karıştır, tek dosya üret
Her kaynak kaldığı yerden devam eder; aynı kaynağı iki süreçte aynı anda çalıştırma.
"""

import argparse
import logging
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root / "src"))

from tokenizers import Tokenizer  # noqa: E402

from mergen.data.pretrain_v4 import SOURCES, collect, mix  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=",".join(SOURCES), help="virgülle ayrılmış kaynak adları")
    ap.add_argument("--scale", type=float, default=1.0, help="kota çarpanı (deneme için 0.001)")
    ap.add_argument("--out", default="data/processed/v4")
    ap.add_argument("--tokenizer", default="data/processed/tokenizer_bpe_v2.json")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--mix", action="store_true")
    args = ap.parse_args()
    out = repo_root / args.out
    out.mkdir(parents=True, exist_ok=True)

    names = [n.strip() for n in args.sources.split(",") if n.strip()]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(out / f"build_{'mix' if args.mix else '_'.join(names)}.log",
                                                      encoding="utf-8")])
    log = logging.getLogger("v4").info

    if args.list:
        total = sum(s.quota for s in SOURCES.values())
        for s in SOURCES.values():
            log(f"{s.name:14s} {s.quota / 1e9:5.2f}B ({s.quota / total:5.1%})  {s.license}  {s.repo}")
        log(f"toplam {total / 1e9:.2f}B token")
        return
    if args.mix:
        m = mix(out, repo_root / "data/processed/bpe_train_v4.bin", repo_root / "data/processed/bpe_val_v4.bin", log=log)
        log(f"tamam: {m['train_tokens']:,} eğitim token'ı -> data/processed/bpe_train_v4.bin")
        for n, s in m["sources"].items():
            log(f"  {n:14s} {s['train_tokens']:>14,} ({s['share']:.1%}) val {s['val_tokens']:,}")
        return

    unknown = [n for n in names if n not in SOURCES]
    if unknown:
        sys.exit(f"bilinmeyen kaynak: {unknown}; --list ile bak")
    tok = Tokenizer.from_file(str(repo_root / args.tokenizer))
    for n in names:
        log(f"== {n} başlıyor (kota {int(SOURCES[n].quota * args.scale):,})")
        st = collect(SOURCES[n], out, tok, scale=args.scale, log=log)
        log(f"== {n}: {st['train']:,} eğitim + {st['val']:,} doğrulama token'ı, {st['docs']:,} belge")


if __name__ == "__main__":
    main()
