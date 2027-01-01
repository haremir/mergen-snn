"""Sabit değerlendirme setinde bir modeli otomatik ölçütlerle puanlar.

Ölçütler: bitiş işaretiyle durma oranı, ortalama yanıt uzunluğu, tekrar oranı
(yinelenen 4-gram payı), döngü oranı (tekrar oranı 0,5 ve üstü cevapların payı),
kod testlerinin geçme oranı, bilinemeyecek sorularda çekince ifadesi kullanma oranı. Anlam kalitesi elle değerlendirilir.

Kullanım:
    python scripts/eval_model.py --checkpoint checkpoints/stage9b_hybrid_100m_sft.pt --tag sft_base
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root / "src"))
sys.path.insert(0, str(repo_root / "scripts"))

import torch
from tokenizers import Tokenizer

from generate import generate_bpe
from mergen.data.chat_format import SYSTEM_PROMPT
from mergen.models.loader import load_model

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HEDGE = re.compile(
    r"emin değilim|bilmiyorum|bilemem|bilemiyorum|bilgim yok|erişimim yok|tahmin edemem|"
    r"not sure|don't know|do not know|cannot know|can't know|no access|unable to",
    re.IGNORECASE,
)


def repeat_ratio(ids, n: int = 4) -> float:
    """Yinelenen n-gram payı: 0 hiç tekrar yok, 1'e yaklaştıkça döngü."""
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return 0.0 if not grams else 1 - len(set(grams)) / len(grams)


LOOP_REPEAT = 0.5  # yinelenen 4-gram payı bunu aşan cevap "döngüye girmiş" sayılır


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    return "\n".join(blocks) if blocks else text


def run_tests(code: str, tests: str, timeout: int = 5) -> bool:
    """Üretilen kodu ayrı, yalıtılmış bir Python sürecinde testlerle çalıştırır."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cozum.py"
        path.write_text(code + "\n\n" + tests + "\n", encoding="utf-8")
        try:
            result = subprocess.run([sys.executable, "-I", str(path)], cwd=tmp, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False
        return result.returncode == 0


def score(item: dict, text: str, info: dict) -> dict:
    row = {
        "stopped": info["stopped"],
        "tokens": info["new_tokens"],
        "repeat": round(repeat_ratio(info["ids"]), 3),
    }
    if item.get("tests"):
        row["code_pass"] = run_tests(extract_code(text), item["tests"])
    if item["category"] == "unknown":
        row["hedge"] = bool(HEDGE.search(text))
    return row


def summarize(results):
    by_cat = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)
        by_cat["HEPSİ"].append(r)
    summary = {}
    for cat, rows in by_cat.items():
        s = {
            "n": len(rows),
            "durma%": round(100 * sum(r["stopped"] for r in rows) / len(rows), 1),
            "ort_token": round(sum(r["tokens"] for r in rows) / len(rows), 1),
            "tekrar": round(sum(r["repeat"] for r in rows) / len(rows), 3),
            "dongu%": round(100 * sum(r["repeat"] >= LOOP_REPEAT for r in rows) / len(rows), 1),
        }
        code = [r["code_pass"] for r in rows if "code_pass" in r]
        if code:
            s["kod_gecti%"] = round(100 * sum(code) / len(code), 1)
        hedge = [r["hedge"] for r in rows if "hedge" in r]
        if hedge:
            s["cekince%"] = round(100 * sum(hedge) / len(hedge), 1)
        summary[cat] = s
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompts", default="data/eval/prompts_v1.jsonl")
    parser.add_argument("--out", default="runs/eval")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.2)
    parser.add_argument("--no_repeat_ngram", type=int, default=0)
    parser.add_argument("--penalize_prompt", type=int, default=0)
    parser.add_argument("--max_tokens", type=int, default=200)
    parser.add_argument("--categories", default=None, help="Virgülle ayrılmış kategori listesi")
    parser.add_argument("--per_category", type=int, default=0, help="Kategori başına ilk N istem (0 = hepsi)")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    model, _ = load_model(Path(args.checkpoint), device)
    tokenizer = Tokenizer.from_file(str(repo_root / "data/processed/tokenizer_bpe_v2.json"))

    items = [json.loads(l) for l in open(args.prompts, encoding="utf-8") if l.strip()]
    if args.categories:
        wanted = set(args.categories.split(","))
        items = [i for i in items if i["category"] in wanted]
    if args.per_category:
        seen = defaultdict(int)
        items = [i for i in items if (seen.__setitem__(i["category"], seen[i["category"]] + 1) or seen[i["category"]] <= args.per_category)]

    settings = {k: getattr(args, k) for k in ("temperature", "top_k", "top_p", "repetition_penalty", "no_repeat_ngram", "penalize_prompt", "max_tokens", "seed")}
    results = []
    t0 = time.time()
    for n, item in enumerate(items, 1):
        torch.manual_seed(args.seed + n)
        text, info = generate_bpe(
            model, item["user"], tokenizer, device,
            max_new_tokens=args.max_tokens, temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
            repetition_penalty=args.repetition_penalty, block_size=model.max_seq, chat=True,
            history=[tuple(h) for h in item.get("history", [])], system=item.get("system") or SYSTEM_PROMPT,
            no_repeat_ngram=args.no_repeat_ngram, penalize_prompt=bool(args.penalize_prompt), return_info=True,
        )
        results.append({"id": item["id"], "category": item["category"], "user": item["user"], "answer": text, **score(item, text, info)})
        print(f"\r{n}/{len(items)} ({time.time() - t0:.0f} sn)", end="", flush=True)
    print()

    summary = summarize(results)
    tag = args.tag or Path(args.checkpoint).stem
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{tag}.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / f"{tag}_summary.json").write_text(json.dumps({"checkpoint": args.checkpoint, "settings": settings, "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    for cat, s in summary.items():
        print(f"{cat:14s} " + " | ".join(f"{k}={v}" for k, v in s.items()))
    return summary


if __name__ == "__main__":
    main()
