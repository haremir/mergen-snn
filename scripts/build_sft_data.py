"""Ham açık veri setlerinden SFT eğitim/doğrulama dosyalarını üretir.

Kaynaklar (data/sft/raw/): OASST2 (İngilizce, çok turlu, Apache-2.0), Turkish-Alpaca,
Turkish-CodeAlpaca-20k. Claude veya Anthropic çıktısı içeren hiçbir kaynak kullanılmaz.

Çıktı satırı: {"system", "user", "assistant", "history": [[user, assistant], ...], "source"}
"""

import argparse
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional

SYSTEM = "Sen Mergen'sin, yardımsever bir asistansın. Bilgisayar bilimi ve kodlama konularında uzmansın."
CS_WORDS = re.compile(
    r"\b(python|javascript|typescript|java|c\+\+|c#|rust|golang|sql|html|css|code|coding|program(?:ming)?|"
    r"function|algorithm|compiler|array|linux|git|api|bug|database|regex|recursion|software|"
    r"kod|algoritma|fonksiyon|program|yazılım|veritabanı|dizi|derleyici)\b|```",
    re.IGNORECASE,
)
MAX_CHARS = 6000  # ~1500 token; daha uzun örnekler atılır


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def oasst_samples(path: Path, lang: str = "en", general: int = 0) -> Iterable[dict]:
    """Her asistan yanıtı (rank 0), kök mesajdan itibaren çok turlu örnek olur."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        messages: Dict[str, dict] = {m["message_id"]: m for m in map(json.loads, f)}
    general_left = general
    for message in messages.values():
        if message["role"] != "assistant" or message["lang"] != lang or message.get("rank") not in (0, None):
            continue
        if message.get("synthetic") or message.get("deleted"):
            continue
        chain: List[dict] = [message]
        while chain[-1].get("parent_id") in messages:
            chain.append(messages[chain[-1]["parent_id"]])
        chain.reverse()  # kökten yaprağa: prompter, assistant, prompter, ... assistant
        if len(chain) % 2 or chain[0]["role"] != "prompter":
            continue
        if any(m["lang"] != lang for m in chain):
            continue
        texts = [m["text"].strip() for m in chain]
        is_cs = bool(CS_WORDS.search(" ".join(texts)))
        if not is_cs:
            if general_left <= 0:
                continue
            general_left -= 1
        pairs = [[texts[i], texts[i + 1]] for i in range(0, len(texts) - 2, 2)]
        yield {"user": texts[-2], "assistant": texts[-1], "history": pairs, "source": "oasst2"}


def alpaca_samples(path: Path, source: str, min_answer: int) -> Iterable[dict]:
    for item in json.load(open(path, encoding="utf-8")):
        instruction, extra, answer = item["instruction"].strip(), (item.get("input") or "").strip(), item["output"].strip()
        user = f"{instruction}\n\n{extra}" if extra else instruction
        if len(answer) >= min_answer:
            yield {"user": user, "assistant": answer, "history": [], "source": source}


def gen_samples(gen_dir: Path) -> Iterable[dict]:
    """gen_data.py çıktıları (ön eğitim metinleri hariç)."""
    for path in sorted(Path(gen_dir).glob("*.jsonl")):
        if path.stem == "textbook":
            continue
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            yield {"user": row["user"], "assistant": row["assistant"], "history": row.get("history", []),
                   "system": row.get("system"), "source": f"gen_{row['task']}"}


def total_chars(sample: dict) -> int:
    return len(sample["user"]) + len(sample["assistant"]) + sum(len(u) + len(a) for u, a in sample["history"])


def build(samples: Iterable[dict], val_percent: int = 2):
    """Tekrarları ve aşırı uzunları eler; kullanıcı metninin özetine göre train/val ayırır."""
    seen = set()
    train, val, dropped = [], [], Counter()
    for sample in samples:
        if total_chars(sample) > MAX_CHARS:
            dropped["uzun"] += 1
            continue
        key = hashlib.sha256((normalize(sample["user"]) + "\x00" + normalize(sample["assistant"])).encode()).hexdigest()
        question = hashlib.sha256(normalize(sample["user"]).encode()).hexdigest()
        if key in seen:
            dropped["tekrar"] += 1
            continue
        seen.add(key)
        sample["system"] = sample.get("system") or SYSTEM  # persona kartları korunur
        # Aynı soru her zaman aynı tarafa düşer: eğitim/doğrulama sızıntısı olmaz.
        (val if int(question[:8], 16) % 100 < val_percent else train).append(sample)
    return train, val, dropped


def write_jsonl(path: Path, rows: List[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="SFT verisi birleştirme")
    parser.add_argument("--raw", default="data/sft/raw")
    parser.add_argument("--out", default="data/sft")
    parser.add_argument("--general_oasst", type=int, default=2000, help="CS dışı İngilizce OASST örneği sayısı")
    parser.add_argument("--min_answer_tr", type=int, default=20)
    parser.add_argument("--min_answer_code", type=int, default=30)
    parser.add_argument("--gen", default="data/gen", help="gen_data.py çıktı klasörü (yoksa atlanır)")
    args = parser.parse_args(argv)
    raw, out = Path(args.raw), Path(args.out)

    def all_samples():
        yield from oasst_samples(raw / "oasst2_ready.jsonl.gz", "en", args.general_oasst)
        yield from alpaca_samples(raw / "turkish_alpaca.json", "tr_alpaca", args.min_answer_tr)
        yield from alpaca_samples(raw / "turkish_codealpaca.json", "tr_codealpaca", args.min_answer_code)
        if Path(args.gen).exists():
            yield from gen_samples(Path(args.gen))

    train, val, dropped = build(all_samples())
    write_jsonl(out / "train_v2.jsonl", train)
    write_jsonl(out / "val_v2.jsonl", val)
    by_source = Counter(s["source"] for s in train)
    multi = sum(1 for s in train if s["history"])
    avg = sum(len(s["assistant"]) for s in train) // max(len(train), 1)
    print(f"train {len(train)} | val {len(val)} | elenen {dict(dropped)}")
    print(f"kaynak {dict(by_source)} | çok turlu {multi} | ort. yanıt {avg} karakter")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
