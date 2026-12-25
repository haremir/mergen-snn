"""Lisansı serbest açık modellerle eğitim verisi üretir (OpenRouter veya doğrudan DeepSeek API).

Anahtar: OPENROUTER_API_KEY veya (--provider deepseek) DEEPSEEK_API_KEY ortam değişkeni.
Bütçe (USD) zorunludur; dolunca durur. Başka model adı veya Çince taşıyan çıktı elenir.
Çıktı: data/gen/<görev>.jsonl (kaldığı yerden devam eder, aynı spec iki kez üretilmez).

Örnekler:
    python scripts/gen_data.py --list
    python scripts/gen_data.py --task code --model deepseek/deepseek-v4.1-flash-1017 --n 20 --budget 0.5 --dry-run
    python scripts/gen_data.py --pilot --models deepseek/deepseek-v4.1-flash-1017,qwen/qwen4-35b-a3b --budget 2
    python scripts/gen_data.py --fetch-passages 3000          # tr_rc için Türkçe Vikipedi pasajları
    python scripts/gen_data.py --provider deepseek --model deepseek-flash --pilot --tasks tool_call,tr_rc --budget 1
"""

import argparse
import json
from collections import Counter
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root / "src"))
sys.path.insert(0, str(repo_root / "scripts"))

from mergen.datagen.client import (ALLOWED_MODELS, DEEPSEEK_MODELS, DEEPSEEK_PRICES, BudgetExceeded, Spend,
                                   check_model, fetch_prices, make_client)
from mergen.datagen.tasks import TASKS, identity_ok, spec_id

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SEED = 20261209
PILOT_N = {"textbook": 4, "cs_qa": 4, "code": 6, "smalltalk": 6, "persona": 6, "unknown": 3, "tool_call": 40, "tr_rc": 30, "tool_call_synth": 20}


def done_ids(path: Path, model: str) -> set:
    if not path.exists():
        return set()
    ids = set()
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        if row.get("model") == model:
            ids.add(row["spec"])
    return ids


def run_task(task: str, model: str, n: int, spend: Spend, prices: dict, out_dir: Path, workers: int, start: int = 0,
             provider: str = "openrouter", client=None) -> dict:
    from eval_model import run_tests  # kod görevleri çalıştırılarak doğrulanır

    cfg = TASKS[task]
    path = out_dir / f"{task}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = done_ids(path, model)
    specs = [s for s in cfg["specs"](start + n, SEED)[start:] if spec_id(s) not in seen]
    client = client or make_client(provider, model, spend, prices, max_tokens=cfg["out_tokens"] * 2)
    lock = threading.Lock()
    stats = {"ok": 0, "rejected": 0, "error": 0, "identity": 0}
    reasons = Counter()

    def work(spec):
        if "run" in cfg:
            rows = cfg["run"](spec, client.chat)
        else:
            out = client.chat(cfg["prompt"](spec), json_mode=cfg.get("json", False))
            kwargs = {"run_tests": run_tests} if task == "code" else {}
            rows = cfg["parse"](spec, out, **kwargs)
        kept = [{k: v for k, v in r.items() if k != "_context"} for r in rows if identity_ok(r)]
        if not kept:
            stats["identity"] += 1
            raise ValueError("kimlik süzgeci")
        return spec, kept

    with ThreadPoolExecutor(max_workers=workers) as pool, open(path, "a", encoding="utf-8") as f:
        futures = [pool.submit(work, s) for s in specs]
        for future in as_completed(futures):
            try:
                spec, rows = future.result()
            except BudgetExceeded:
                for other in futures:
                    other.cancel()
                stats["error"] += 1
                break
            except ValueError as error:
                stats["rejected"] += 1
                reasons[str(error)[:60]] += 1
                continue
            except RuntimeError as error:
                print(f"  hata: {str(error)[:120]}")
                stats["error"] += 1
                continue
            with lock:
                for row in rows:
                    f.write(json.dumps({**row, "spec": spec_id(spec), "model": model, "license": client.license}, ensure_ascii=False) + "\n")
                f.flush()
            stats["ok"] += 1
    stats["reasons"] = reasons.most_common(5)
    return stats


def estimate(task: str, model: str, n: int, prices: dict) -> float:
    """Kaba tahmin: istem ~300 token (görev başka söylemiyorsa), çağrı sayısı görevden."""
    price = prices.get(model)
    if not price:
        return float("nan")
    cfg = TASKS[task]
    return n * cfg.get("calls", 1) * (cfg.get("in_tokens", 300) * price["in"] + cfg["out_tokens"] * price["out"]) / 1e6


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="İzinli modelleri ve fiyatlarını göster")
    parser.add_argument("--provider", choices=["openrouter", "deepseek"], default="openrouter")
    parser.add_argument("--tasks", help="--pilot için görevler (virgülle); verilmezse hepsi")
    parser.add_argument("--fetch-passages", type=int, metavar="N", help="tr_rc için N Türkçe Vikipedi pasajı indir")
    parser.add_argument("--task", choices=sorted(TASKS))
    parser.add_argument("--model")
    parser.add_argument("--models", help="--pilot için virgülle ayrılmış modeller")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--start", type=int, default=0, help="Spec listesinde başlangıç (paralel parçalar için)")
    parser.add_argument("--budget", type=float, help="Bu çalıştırmanın USD üst sınırı")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default=str(repo_root / "data/gen"))
    parser.add_argument("--pilot", action="store_true", help="Her görevden birkaç örnek, her model için")
    parser.add_argument("--dry-run", action="store_true", help="İstek atmadan ilk istemi ve tahmini maliyeti göster")
    args = parser.parse_args(argv)

    if args.fetch_passages:
        from mergen.datagen.passages import fetch_wiki_passages
        from mergen.datagen.tasks import PASSAGES_TR
        print(f"{fetch_wiki_passages(args.fetch_passages, PASSAGES_TR)} pasaj -> {PASSAGES_TR}")
        return

    if args.provider == "deepseek":
        prices = {m: {"in": p["miss"], "out": p["out"]} for m, p in DEEPSEEK_PRICES.items()}
    else:
        prices = fetch_prices()
    if args.list:
        for model, license_ in DEEPSEEK_MODELS.items():
            p = DEEPSEEK_PRICES[model]
            print(f"[deepseek] {model:34s} giriş ${p['miss']:.3f} / çıkış ${p['out']:.3f} (1M token, yoğun saat) | {license_}")
        for model, license_ in ALLOWED_MODELS.items():
            p = prices.get(model)
            price = f"giriş ${p['in']:.3f} / çıkış ${p['out']:.3f} (1M token)" if p else "fiyat yok"
            print(f"{model:45s} {price} | {license_}")
        return

    if args.pilot:
        models = args.models or args.model or ""
        wanted = [t.strip() for t in args.tasks.split(",")] if args.tasks else list(PILOT_N)
        jobs = [(t, m.strip(), PILOT_N[t]) for m in models.split(",") if m.strip() for t in wanted]
    else:
        if not (args.task and args.model):
            parser.error("--task ve --model gerekli (veya --pilot / --list)")
        jobs = [(args.task, args.model, args.n)]
    for _, model, _ in jobs:
        check_model(model, args.provider)

    total = sum(estimate(t, m, n, prices) for t, m, n in jobs)
    print(f"Tahmini maliyet: ${total:.4f} ({len(jobs)} iş)")
    if args.dry_run:
        task, _, _ = jobs[0]
        spec = TASKS[task]["specs"](1, SEED)[0]
        print("İlk istem:\n" + TASKS[task]["prompt"](spec)[0]["content"])
        return
    if args.budget is None:
        parser.error("--budget zorunlu (USD)")

    spend = Spend(budget_usd=args.budget)
    for task, model, n in jobs:
        print(f"[{task}] {model} n={n} ...", flush=True)
        stats = run_task(task, model, n, spend, prices, Path(args.out), args.workers, args.start, args.provider)
        print(f"  kabul {stats['ok']} | elenen {stats['rejected']} (kimlik {stats['identity']}) | hata {stats['error']} "
              f"| toplam harcama ${spend.usd:.4f}")
        if stats.get("reasons"):
            print("  eleme gerekçeleri: " + "; ".join(f"{r} x{n}" for r, n in stats["reasons"]))
        if spend.usd >= spend.budget_usd:
            print("Bütçe doldu, duruldu.")
            break
    print(f"Bitti: {spend.calls} çağrı, {spend.prompt_tokens} giriş + {spend.completion_tokens} çıkış token, ${spend.usd:.4f}")


if __name__ == "__main__":
    main()
