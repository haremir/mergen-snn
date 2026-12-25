"""Ön eğitim verisi v4'ü topla (5B token, lisansı temiz açık kaynaklar).

Örnekler:
  python scripts/build_pretrain_v4.py --list
  python scripts/build_pretrain_v4.py --sources wiki_tr --scale 0.001   # küçük deneme
  python scripts/build_pretrain_v4.py --sources fineweb_edu,code        # gerçek toplama
  python scripts/build_pretrain_v4.py --mix                             # karıştır, tek dosya üret
  python scripts/build_pretrain_v4.py --prepare-icp en,tr                # Vikipedi'yi topla + ICP sırası
  python scripts/build_pretrain_v4.py --sources cosmo_stanford,wiki_icp_en,gen_tools --out data/processed/base
  python scripts/build_pretrain_v4.py --mix-base                        # taban model karışımı (K40)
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
    ap.add_argument("--mix-base", action="store_true", help="taban model karışımı (BASE_MIX) -> bpe_train_base.bin")
    ap.add_argument("--prepare-icp", metavar="DİLLER", help="en,tr: Vikipedi topla, gömme + ICP sırası")
    args = ap.parse_args()
    out = repo_root / args.out
    out.mkdir(parents=True, exist_ok=True)

    names = [n.strip() for n in args.sources.split(",") if n.strip()]
    if args.mix or args.mix_base:
        tag = "mix_base" if args.mix_base else "mix"
    elif args.prepare_icp:
        tag = "icp_" + args.prepare_icp.replace(",", "_")
    else:
        tag = "_".join(names) if len(names) <= 4 else f"{len(names)}_kaynak"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(out / f"build_{tag}.log", encoding="utf-8")])
    log = logging.getLogger("v4").info

    if args.list:
        total = sum(s.quota for s in SOURCES.values())
        for s in SOURCES.values():
            log(f"{s.name:14s} {s.quota / 1e9:5.2f}B ({s.quota / total:5.1%})  {s.license}  {s.repo}")
        log(f"toplam {total / 1e9:.2f}B token")
        return
    if args.prepare_icp:
        from huggingface_hub import HfFileSystem
        from mergen.data import icp
        from mergen.data.pretrain_v4 import list_files as _files
        tok = Tokenizer.from_file(str(repo_root / args.tokenizer))
        fs = HfFileSystem()
        for lang in args.prepare_icp.split(","):
            src = SOURCES[f"wiki_icp_{lang}"]
            raw = SOURCES[f"wiki_{lang}"]
            articles = repo_root / f"data/raw/wiki_icp/{lang}.articles.jsonl"

            def rows():
                import pyarrow.parquet as pq
                for path in _files(raw):
                    with fs.open(f"datasets/{raw.repo}/{path}", "rb") as fh:
                        pf = pq.ParquetFile(fh)
                        for g in range(pf.num_row_groups):
                            yield from pf.read_row_group(g, columns=["title", "text"]).to_pylist()

            st = icp.collect_articles(rows(), int(src.quota * 1.03), tok, articles, log=log)
            log(f"{lang}: {st['docs']:,} makale, {st['tokens']:,} token -> {articles}")
            icp.build_order(articles, repo_root / src.repo, log=log)
        return
    if args.mix_base:
        from mergen.data.pretrain_v4 import mix_base
        m = mix_base(repo_root / "data/processed/bpe_train_base.bin", repo_root / "data/processed/bpe_val_base.bin", log=log)
        log(f"tamam: {m['train_tokens']:,} eğitim token'ı -> data/processed/bpe_train_base.bin")
        for n, s in m["sources"].items():
            log(f"  {n:20s} {s['train_tokens']:>14,} ({s['share']:.1%}) tekrar {s['repeat']} val {s['val_tokens']:,}")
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
