"""In-Context Pretraining düzeni (Shi vd., ICLR 2024): benzer belgeler art arda dizilir (K40).

Adımlar: (1) Vikipedi makalelerini token kotasına kadar topla (ön eğitim doğrulama ayrımındakiler
hariç), (2) başlık + girişten çok dilli gömme vektörü çıkar, (3) her makalenin en yakın k komşusunu
bul, (4) açgözlü gezinme: ziyaret edilmemiş en yakın komşuya geç, yoksa rastgele bir makaleye atla.
Çıktı sıralı jsonl'dir; `pretrain_v4` "ordered" kaynağı onu sırasıyla token'a çevirir. Karıştırma
65.536 token'lık bloklarla yapıldığı için blok içindeki komşuluk eğitimde korunur.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable, List

import numpy as np

EMBED_MODEL = "intfloat/multilingual-e5-small"  # MIT; RAG dizini de bunu kullanıyor
EMBED_CHARS = 600


def collect_articles(rows: Iterable[dict], token_quota: int, tokenizer, out: Path, log=print, batch: int = 512) -> dict:
    """Satırlardan (title, text) makaleleri kotaya kadar jsonl'e yazar."""
    from mergen.data.pretrain_v4 import clean_text, is_val, row_wiki

    out.parent.mkdir(parents=True, exist_ok=True)
    tokens = docs = 0
    buf: List[dict] = []

    def flush(f):
        nonlocal tokens, docs
        texts = [f"{r['title']}\n\n{r['text']}" for r in buf]
        for r, enc in zip(buf, tokenizer.encode_batch(texts, add_special_tokens=False)):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            tokens += len(enc.ids) + 1
            docs += 1
        buf.clear()

    with open(out, "w", encoding="utf-8") as f:
        for row in rows:
            doc = row_wiki(row)
            if not doc:
                continue
            doc = clean_text(doc)
            if is_val(doc):
                continue
            title, _, text = doc.partition("\n\n")
            buf.append({"title": title, "text": text})
            if len(buf) >= batch:
                flush(f)
                if docs % 50_000 < batch:
                    log(f"icp toplama: {docs:,} makale, {tokens:,} token")
                if tokens >= token_quota:
                    break
        if buf and tokens < token_quota:
            flush(f)
    return {"docs": docs, "tokens": tokens}


def embed(texts: List[str], model_name: str = EMBED_MODEL, batch: int = 128, log=print) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")
    model.max_seq_length = 128
    out = []
    for i in range(0, len(texts), batch * 40):
        chunk = [f"passage: {t[:EMBED_CHARS]}" for t in texts[i:i + batch * 40]]
        out.append(model.encode(chunk, batch_size=batch, normalize_embeddings=True, convert_to_numpy=True).astype(np.float16))
        log(f"icp gömme: {min(i + batch * 40, len(texts)):,}/{len(texts):,}")
    return np.concatenate(out)


def knn(emb: np.ndarray, k: int = 10, chunk: int = 512) -> np.ndarray:
    """Kosinüs benzerliğine göre her satırın k komşusu (kendisi hariç)."""
    import torch

    x = torch.from_numpy(emb.astype(np.float32))
    out = np.empty((len(x), k), dtype=np.int64)
    for i in range(0, len(x), chunk):
        scores = x[i:i + chunk] @ x.T
        scores[torch.arange(scores.size(0)), torch.arange(i, i + scores.size(0))] = -2.0
        out[i:i + chunk] = scores.topk(k, dim=1).indices.numpy()
    return out


def greedy_order(neighbors: np.ndarray, seed: int = 0) -> List[int]:
    """Ziyaret edilmemiş en yakın komşuya geçerek tüm düğümleri bir kez dolaşır."""
    n = len(neighbors)
    rng = random.Random(seed)
    jumps = list(range(n))
    rng.shuffle(jumps)
    visited = np.zeros(n, dtype=bool)
    order, cur, j = [], None, 0
    while len(order) < n:
        if cur is None:
            while visited[jumps[j]]:
                j += 1
            cur = jumps[j]
        visited[cur] = True
        order.append(cur)
        nxt = next((int(c) for c in neighbors[cur] if not visited[c]), None)
        cur = nxt
    return order


def build_order(articles: Path, out: Path, seed: int = 0, log=print, embed_fn=embed) -> dict:
    rows = [json.loads(line) for line in open(articles, encoding="utf-8")]
    emb = embed_fn([f"{r['title']}. {r['text']}" for r in rows], log=log)
    neighbors = knn(emb)
    order = greedy_order(neighbors, seed)
    with open(out, "w", encoding="utf-8") as f:
        for i in order:
            f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
    # Ardışık çiftlerin ortalama benzerliği: rastgele sıraya göre ne kadar ilişkili?
    a, b = emb[order[:-1]].astype(np.float32), emb[order[1:]].astype(np.float32)
    rand = np.random.default_rng(seed).permutation(len(emb))
    r1, r2 = emb[rand[:-1]].astype(np.float32), emb[rand[1:]].astype(np.float32)
    stats = {"docs": len(rows), "adjacent_sim": float((a * b).sum(1).mean()), "random_sim": float((r1 * r2).sum(1).mean())}
    log(f"icp sıralama: {stats}")
    return stats
