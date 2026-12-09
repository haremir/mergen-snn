"""OpenRouter ile eğitim verisi üretir (lisansı serbest açık modellerle).

Anahtar: OPENROUTER_API_KEY ortam değişkeni. Bütçe (USD) zorunludur; dolunca durur.
Çıktı: data/gen/<görev>.jsonl (kaldığı yerden devam eder, aynı spec iki kez üretilmez).

Örnekler:
    python scripts/gen_data.py --list
    python scripts/gen_data.py --task code --model deepseek/deepseek-v4.1-flash-1017 --n 20 --budget 0.5 --dry-run
    python scripts/gen_data.py --pilot --models deepseek/deepseek-v4.1-flash-1017,qwen/qwen4-35b-a3b --budget 2
"""

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root / "src"))
sys.path.insert(0, str(repo_root / "scripts"))

from mergen.datagen.client import ALLOWED_MODELS, BudgetExceeded, OpenRouter, Spend, check_model, fetch_prices
from mergen.datagen.tasks import TASKS, spec_id

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SEED = 20261209
PILOT_N = {"textbook": 4, "cs_qa": 4, "code": 6, "smalltalk": 6, "persona": 6, "unknown": 3}


def done_ids(path: Path, model: str) -> set:
    if not path.exists():
        return set()
    ids = set()
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        if row.get("model") == model:
            ids.add(row["spec"])
    return ids


def run_task(task: str, model: str, n: int, spend: Spend, prices: dict, out_dir: Path, workers: int, start: int = 0) -> dict:
    from eval_model import run_tests  # kod görevleri çalıştırılarak doğrulanır

    cfg = TASKS[task]
    path = out_dir / f"{task}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = done_ids(path, model)
    specs = [s for s in cfg["specs"](start + n, SEED)[start:] if spec_id(s) not in seen]
    client = OpenRouter(model, spend, prices, max_tokens=cfg["out_tokens"] * 2)
    lock = threading.Lock()
    stats = {"ok": 0, "rejected": 0, "error": 0}

    def work(spec):
        out = client.chat(cfg["prompt"](spec))
        kwargs = {"run_tests": run_tests} if task == "code" else {}
        return spec, cfg["parse"](spec, out, **kwargs)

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
            except ValueError:
                stats["rejected"] += 1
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
    return stats


def estimate(task: str, model: str, n: int, prices: dict) -> float:
    price = prices.get(model)
    if not price:
        return float("nan")
    out_tokens = TASKS[task]["out_tokens"]
    return n * (300 * price["in"] + out_tokens * price["out"]) / 1e6  # istem ~300 token varsayımı


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="İzinli modelleri ve fiyatlarını göster")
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

    prices = fetch_prices()
    if args.list:
        for model, license_ in ALLOWED_MODELS.items():
            p = prices.get(model)
            price = f"giriş ${p['in']:.3f} / çıkış ${p['out']:.3f} (1M token)" if p else "fiyat yok"
            print(f"{model:45s} {price} | {license_}")
        return

    if args.pilot:
        jobs = [(t, m.strip(), n) for m in (args.models or "").split(",") if m.strip() for t, n in PILOT_N.items()]
    else:
        if not (args.task and args.model):
            parser.error("--task ve --model gerekli (veya --pilot / --list)")
        jobs = [(args.task, args.model, args.n)]
    for _, model, _ in jobs:
        check_model(model)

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
        stats = run_task(task, model, n, spend, prices, Path(args.out), args.workers, args.start)
        print(f"  kabul {stats['ok']} | elenen {stats['rejected']} | hata {stats['error']} | toplam harcama ${spend.usd:.4f}")
        if spend.usd >= spend.budget_usd:
            print("Bütçe doldu, duruldu.")
            break
    print(f"Bitti: {spend.calls} çağrı, {spend.prompt_tokens} giriş + {spend.completion_tokens} çıkış token, ${spend.usd:.4f}")


if __name__ == "__main__":
    main()
