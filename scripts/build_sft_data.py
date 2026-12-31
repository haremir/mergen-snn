"""Ham açık veri setlerinden SFT eğitim/doğrulama dosyalarını üretir.

Kaynaklar (data/sft/raw/): OASST2 (İngilizce, çok turlu, Apache-2.0), Turkish-Alpaca,
Turkish-CodeAlpaca-20k. Claude veya Anthropic çıktısı içeren hiçbir kaynak kullanılmaz.

Çıktı satırı: {"system", "user", "assistant", "history": [[user, assistant], ...], "source"}
Araç diyaloğu satırı: {"system", "tools", "messages", "source"} (`chat_format.tool_dialogue_segments`).

K49 karışımı (taban modelin ince ayarı: sohbet + araç çağırma + belgeden okuma; kod ve CS yok):
    python scripts/build_sft_data.py --mix k49          # → data/sft/train_v3.jsonl, val_v3.jsonl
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

SYSTEM = "Sen Mergen'sin, yardımsever bir asistansın. Bilgisayar bilimi ve kodlama konularında uzmansın."  # v2 karışımı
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
    if "messages" in sample:
        return sum(len(str(m.get("content") or "")) for m in sample["messages"]) + len(json.dumps(sample["tools"]))
    return len(sample["user"]) + len(sample["assistant"]) + sum(len(u) + len(a) for u, a in sample["history"])


def _texts(sample: dict):
    """Tekrar ve train/val ayrımı için (kullanıcı, asistan) metni."""
    if "messages" in sample:
        users = [m["content"] for m in sample["messages"] if m["role"] == "user"]
        return users[0], json.dumps(sample["messages"], ensure_ascii=False)
    return sample["user"] + "".join(u for u, _ in sample["history"]), sample["assistant"]


# --- K49 karışımı ---------------------------------------------------------------------------------

K49 = {  # kaynak: (örnek sayısı, tekrar); sayı None = hepsi
    "chat_tr": (12000, 1), "chat_en": (6000, 1), "tools": (None, 2),
    "rag_squad": (5000, 1), "rag_hotpot": (2500, 1), "rag_boolq": (1200, 1), "rag_drop": (1200, 1), "rag_tr": (None, 2),
}
K49_MAX_CHARS = 7000  # belgeli örnekler uzun; 2048 token sınırının altında kalsın


def k49_samples(args, rng) -> Iterable[dict]:
    from mergen.data.chat_format import SYSTEM_PROMPT
    from mergen.data.reading_comprehension import build_texts, raft_to_chat
    from mergen.datagen.tasks import identity_ok

    def take(name, rows):
        n, repeat = K49[name]
        rows = [r for r in rows if identity_ok({"t": json.dumps(r, ensure_ascii=False)}) or r.get("_context_ok")]
        rng.shuffle(rows)
        for r in rows[:n] * repeat:
            yield {**r, "source": name}

    # sohbet: Türkçe Alpaca (v2 dosyasından, kod ve CS dışı) ve OASST2 genel İngilizce, çok turlu
    v2 = [json.loads(l) for l in open(Path(args.out) / "train_v2.jsonl", encoding="utf-8")]
    chat_tr = [{"system": SYSTEM_PROMPT, "user": s["user"], "assistant": s["assistant"], "history": s["history"]}
               for s in v2 if s["source"] == "tr_alpaca" and not CS_WORDS.search(s["user"] + s["assistant"])]
    yield from take("chat_tr", chat_tr)
    chat_en = [{"system": SYSTEM_PROMPT, "user": s["user"], "assistant": s["assistant"], "history": s["history"]}
               for s in oasst_samples(Path(args.raw) / "oasst2_ready.jsonl.gz", "en", general=10 ** 6)
               if not CS_WORDS.search(s["user"] + s["assistant"] + json.dumps(s["history"]))]
    yield from take("chat_en", chat_en)

    # araç çağırma (DeepSeek üretimi; değerlendirme setindeki araç şemaları burada yok)
    tools = []
    for name in ("tool_call", "tool_call_synth"):
        for line in open(Path(args.gen) / f"{name}.jsonl", encoding="utf-8"):
            row = json.loads(line)
            tools.append({"system": row["system"], "tools": row["tools"], "messages": row["messages"]})
    yield from take("tools", tools)

    # belgeden okuma: RAFT biçimi (ön eğitimdekiyle aynı), sohbet turlarına bölünmüş
    import pyarrow.parquet as pq
    rc = Path(args.rc)
    files = {"rag_squad": ("squad", rc / "squad_v2/squad_v2/train-00000-of-00001.parquet"),
             "rag_hotpot": ("hotpot", rc / "hotpot_qa/distractor/train-00000-of-00002.parquet"),
             "rag_boolq": ("boolq", rc / "boolq/data/train-00000-of-00001.parquet"),
             "rag_drop": ("drop", rc / "drop/data/train-00000-of-00001.parquet")}
    for name, (fmt, path) in files.items():
        table = pq.read_table(path)
        n = K49[name][0] * (6 if fmt in ("squad", "drop") else 1)  # pasaj başına birkaç soru: satır fazla alınır
        start = rng.randrange(max(1, table.num_rows - n))
        rows = table.slice(start, n).to_pylist()  # ardışık: aynı pasajın soruları bir arada
        chats = [c for c in (raft_to_chat(x, "en") for x in build_texts(fmt, rows, f"k49-{name}")) if c]
        yield from take(name, chats)
    tr = [raft_to_chat(json.loads(l)["text"], "tr") for l in open(Path(args.gen) / "tr_rc.jsonl", encoding="utf-8")]
    yield from take("rag_tr", [c | {"_context_ok": True} for c in tr if c])



def build(samples: Iterable[dict], val_percent: int = 2, max_chars: int = MAX_CHARS, allow_repeat: bool = False):
    """Tekrarları ve aşırı uzunları eler; kullanıcı metninin özetine göre train/val ayırır.

    allow_repeat: karışımın bilerek tekrarladığı kaynaklar (K49 `tekrar`) elenmez.
    """
    seen = set()
    train, val, dropped = [], [], Counter()
    for sample in samples:
        sample.pop("_context_ok", None)
        if total_chars(sample) > max_chars:
            dropped["uzun"] += 1
            continue
        user, assistant = _texts(sample)
        key = hashlib.sha256((normalize(user) + "\x00" + normalize(assistant)).encode()).hexdigest()
        question = hashlib.sha256(normalize(user).encode()).hexdigest()
        if key in seen and not allow_repeat:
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
    parser.add_argument("--rc", default="data/raw/rc", help="Okuma-anlama setleri (K49)")
    parser.add_argument("--mix", choices=["v2", "k49"], default="v2")
    parser.add_argument("--seed", type=int, default=20261231)
    args = parser.parse_args(argv)
    raw, out = Path(args.raw), Path(args.out)

    if args.mix == "k49":
        import random
        train, val, dropped = build(k49_samples(args, random.Random(args.seed)), max_chars=K49_MAX_CHARS,
                                    allow_repeat=True)
        random.Random(args.seed).shuffle(train)
        write_jsonl(out / "train_v3.jsonl", train)
        write_jsonl(out / "val_v3.jsonl", val)
        print(f"train {len(train)} | val {len(val)} | elenen {dict(dropped)}")
        print(f"kaynak {dict(Counter(s['source'] for s in train))}")
        return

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
