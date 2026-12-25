"""Türkçe Vikipedi'den soru-cevap üretimi için pasaj örneklemi (CC BY-SA 4.0, wikimedia/wikipedia).

Makalenin giriş kısmından 400-1200 karakterlik pasajlar alınır. Ön eğitim doğrulama ayrımına
düşen makaleler (pretrain_v4.is_val) alınmaz; böylece üretilen veri doğrulama setine sızmaz.
"""

import json
import random
from pathlib import Path
from typing import Iterator, List

from mergen.data.pretrain_v4 import SOURCES, clean_text, is_val, list_files, row_wiki

MIN_CHARS, MAX_CHARS = 400, 1200


def article_passages(text: str, max_passages: int = 2) -> List[str]:
    """Paragrafları sırayla biriktirip MIN..MAX karakterlik pasajlar yapar; başlık/liste satırlarını atlar."""
    paras = [p.strip() for p in text.split("\n") if len(p.strip()) >= 80 and not p.strip().startswith(("-", "*", "|"))]
    out, cur = [], ""
    for p in paras:
        if len(p) > MAX_CHARS:
            p = p[:MAX_CHARS].rsplit(". ", 1)[0] + "."
        if cur and len(cur) + len(p) + 1 > MAX_CHARS:
            if len(cur) >= MIN_CHARS:
                out.append(cur)
            cur = ""
            if len(out) >= max_passages:
                break
        cur = f"{cur}\n{p}" if cur else p
    if len(out) < max_passages and len(cur) >= MIN_CHARS:
        out.append(cur)
    return out[:max_passages]


def iter_articles(fs=None) -> Iterator[dict]:
    import pyarrow.parquet as pq
    if fs is None:
        from huggingface_hub import HfFileSystem
        fs = HfFileSystem()
    src = SOURCES["wiki_tr"]
    for path in list_files(src):
        with fs.open(f"datasets/{src.repo}/{path}", "rb") as fh:
            pf = pq.ParquetFile(fh)
            for g in range(pf.num_row_groups):
                yield from pf.read_row_group(g, columns=["title", "text"]).to_pylist()


def fetch_wiki_passages(n: int, out: Path, seed: int = 0, articles=None) -> int:
    """n pasaj toplayıp jsonl yazar ({"title", "text"}); yazılan sayıyı döndürür."""
    rng = random.Random(seed)
    rows = []
    for row in articles if articles is not None else iter_articles():
        doc = row_wiki(row)
        if not doc or is_val(clean_text(doc) or ""):
            continue
        if rng.random() < 0.5:  # aynı bölgeden yığılmasın diye makalelerin yarısı atlanır
            continue
        for text in article_passages(row["text"]):
            rows.append({"title": row["title"], "text": text})
        if len(rows) >= n:
            break
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows[:n]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return min(len(rows), n)
