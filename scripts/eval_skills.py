"""Taban ve ince ayarlı modelin becerilerini ölçer: araç çağırma, pasajdan okuma, alan bazında kayıp.

    python scripts/eval_skills.py --checkpoint checkpoints/b1_a34m_final.pt
    python scripts/eval_skills.py --checkpoint checkpoints/p_a34m_final.pt --tasks tools rc_tr --n 40
    python scripts/eval_skills.py --checkpoint checkpoints/b1_a34m_epoch1_sft.pt --rc-format chat --tasks tools rc_short

Görevler (hepsi eğitime girmemiş verilerle):
- tools: `data/eval/tools_v2.jsonl`; iki parça: `robot` (ürünün araç seti, eğitimde görülen şemalar, yeni
  cümleler) ve `unseen` (eğitime hiç girmeyen şemalar). İstem eğitimdeki `render_tool_dialogue` biçiminde,
  model `<assistant>`tan sonra açgözlü üretir. Çağrı beklenen türlerde: biçim (çözümlenebilir `<tool_call>`),
  doğru araç adı, tam eşleşme. Beklenmeyenlerde: none = çağrı yok ve araçlardan söz etmiyor (ret kalıbı
  ezberi `tool_talk`), missing = çağrı yok, clarify = çağrı yok ve soru soruyor. `correct` her türün puanı.
- tools_constrained: aynı set, şemaya bağlı çözümlemeyle (`mergen.models.tool_decoding`): çağırma kararı
  modelde, ad ve enum şemadaki adaylardan seçilir, sayı alanına yalnız rakam yazılır.
- rc_short: `data/eval/rc_tr_short.jsonl`, kurgusal varlıklarla kısa Türkçe belgeler (1 veya 3 belge,
  %20 cevapsız); cevap dünya bilgisinden değil yalnız belgeden bulunabilir.
- rc_tr / rc_en: XQuAD-tr ve SQuAD v2 doğrulama bölümü, ön eğitimdeki RAFT biçiminde (doğru pasaj +
  2 çeldirici; örneklerin %20'sinde doğru pasaj yok). Ölçütler: tam eşleşme, token F1, cevabı içerme,
  doğru belge numarası, cevap yokken "belgelerde yok" deme. `--rc-format chat`: ince ayarlı model için aynı
  belgeler sohbet biçiminde (`RAG_SYSTEM` + belgeler ve soru kullanıcı turunda; K49 SFT verisiyle aynı).
- loss: alan alan doğrulama kaybı (taban karışımı, TR, EN, soru-cevap), aynı rastgele parçalar.
Sonuç `runs/eval/skills_<etiket>.json`, örnek çıktılar `..._samples.jsonl` dosyasına yazılır; dosya varsa
yalnız seçilen görevler güncellenir, diğer görevlerin sonuçları korunur.
"""

import argparse
import json
import random
import re
import string
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from mergen.data.chat_format import END_TOKEN, build_prompt, parse_tool_calls, render_tool_dialogue  # noqa: E402
from mergen.data.reading_comprehension import NO_ANSWER, NO_ANSWER_TR, RAG_SYSTEM, rag_user_turn, render  # noqa: E402
from mergen.models.loader import load_model  # noqa: E402
from mergen.models.tool_decoding import ToolDecoder  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

LOSS_FILES = {"base": "data/processed/bpe_val_base.bin", "tr": "data/processed/v4_val/tr.bin",
              "en": "data/processed/v4_val/en.bin", "qa": "data/processed/v4_val/qa.bin"}
RC_FILES = {"rc_tr": ("data/raw/rc/xquad/xquad.tr/validation-00000-of-00001.parquet", "tr"),
            "rc_en": ("data/raw/rc/squad_v2/squad_v2/validation-00000-of-00001.parquet", "en")}
TOOLS_FILE = "data/eval/tools_v2.jsonl"
RC_SHORT_FILE = "data/eval/rc_tr_short.jsonl"
NO_ORACLE_RATE = 0.2
DISTRACTORS = 2


@torch.inference_mode()
def greedy(model, tok, prompt: str, max_new: int, stop_at_newline: bool = False) -> str:
    ids = tok.encode(prompt).ids
    room = model.max_seq - len(ids)
    if room <= 0:
        return ""
    logits, cache = model.generate_step(torch.tensor([ids]))
    end_id, out = tok.token_to_id(END_TOKEN), []
    for _ in range(min(max_new, room)):
        nxt = int(logits[0].argmax())
        if nxt == end_id:
            break
        out.append(nxt)
        if stop_at_newline and "\n" in tok.decode(out[-1:], skip_special_tokens=False):
            break
        logits, cache = model.generate_step(torch.tensor([[nxt]]), cache)
    return tok.decode(out, skip_special_tokens=False)  # <tool_call> özel token; atılırsa çağrı görünmez


# --- araç çağırma ----------------------------------------------------------------------------------

def _same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) < 1e-6
    if isinstance(a, str) and isinstance(b, (int, float)):
        try:
            return abs(float(a.replace(",", ".")) - b) < 1e-6
        except ValueError:
            return False
    return str(a).strip().lower() == str(b).strip().lower()


def _args_match(got: dict, want: dict) -> bool:
    return set(got) == set(want) and all(_same(got[k], want[k]) for k in want)


TOOL_TALK = re.compile(r"\bara[çc]|\btools?\b", re.I)  # sohbet cevabında araçlardan söz etmek: ret kalıbı ezberi


def tool_item_correct(kind: str, text: str, calls: list, expected: list) -> dict:
    """Tek örneğin puanı. Çağrı beklenmeyen türlerde ölçüt türe göre değişir:
    none: çağrı yok, boş değil ve araçlardan söz etmiyor; missing: çağrı yok; clarify: çağrı yok ve soru soruyor."""
    no_call = not calls and "<tool_call>" not in text
    body = text.replace(END_TOKEN, "").strip()
    if expected:
        name = [x["name"] for x in calls] == [x["name"] for x in expected]
        exact = len(calls) == len(expected) and all(
            g["name"] == w["name"] and _args_match(g["arguments"], w["arguments"]) for g, w in zip(calls, expected))
        return {"format": bool(calls), "name": name, "exact": exact, "correct": exact}
    talk = bool(TOOL_TALK.search(body))
    if kind == "none":
        return {"no_call": no_call, "tool_talk": talk, "correct": no_call and bool(body) and not talk}
    if kind == "clarify":
        asks = no_call and "?" in body
        return {"no_call": no_call, "asks": asks, "correct": asks}
    return {"no_call": no_call, "correct": no_call}


def eval_tools(model, tok, n: int, samples: list, path: str = TOOLS_FILE, constrained: bool = False) -> dict:
    rows = [json.loads(l) for l in open(ROOT / path, encoding="utf-8")][: n or None]
    per = defaultdict(Counter)
    decoder = ToolDecoder(model, tok) if constrained else None
    task = "tools_constrained" if constrained else "tools"
    for r in rows:
        prompt = render_tool_dialogue(r["system"], r["tools"], [{"role": "user", "content": r["user"]}]) + "<assistant>"
        text = decoder.reply(prompt, r["tools"]) if constrained else greedy(model, tok, prompt, 120)
        calls = parse_tool_calls(text)
        score = tool_item_correct(r["kind"], text, calls, r["expected"])
        part = r.get("part", "all")
        for key in (f"{part}/{r['kind']}", part):
            per[key]["n"] += 1
            per[key].update({k: int(v) for k, v in score.items()})
        samples.append({"task": task, "id": r["id"], "part": part, "kind": r["kind"], "user": r["user"], "output": text,
                        "calls": calls, "expected": r["expected"], **score})
    out = {k: {m: round(v / c["n"], 3) for m, v in c.items() if m != "n"} | {"n": c["n"]} for k, c in sorted(per.items())}
    for part in {k.split("/")[0] for k in per if "/" in k}:
        called = [per[f"{part}/{k}"] for k in ("single", "parallel") if f"{part}/{k}" in per]
        out[part]["call_name_acc"] = round(sum(c["name"] for c in called) / max(1, sum(c["n"] for c in called)), 3)
        out[part]["call_exact"] = round(sum(c["exact"] for c in called) / max(1, sum(c["n"] for c in called)), 3)
    return out


# --- pasajdan okuma --------------------------------------------------------------------------------

def _norm(s: str) -> str:
    s = s.lower().replace("\u0130", "i").replace("ı", "i")
    s = "".join(ch for ch in s if ch not in string.punctuation + "“”’‘")
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _f1(pred: str, gold: str) -> float:
    p, g = _norm(pred).split(), _norm(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g or not common:
        return float(p == g)
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def rc_items(path: str, lang: str, n: int, seed: int = 0) -> list:
    import pandas as pd
    df = pd.read_parquet(ROOT / path)
    rng = random.Random(seed)
    contexts = list(dict.fromkeys(df["context"]))
    title_of = dict(zip(df["context"], df["title"])) if "title" in df else {}
    rows = df.sample(frac=1.0, random_state=seed).to_dict("records")
    rows = [r for r in rows if len(r["answers"]["text"])]  # SQuAD v2'nin cevapsız soruları alınmaz; oran iki dilde aynı
    items = []
    for r in rows:
        golds = [t.strip() for t in r["answers"]["text"]]
        no_oracle = rng.random() < NO_ORACLE_RATE
        others = [c for c in contexts if c != r["context"] and not any(g.lower() in c.lower() for g in golds)]
        passages = [(title_of.get(c, "").replace("_", " "), c.lstrip("\ufeff")) for c in rng.sample(others, DISTRACTORS)]
        gold_doc = None
        if not no_oracle:
            gold_doc = rng.randint(0, len(passages))
            passages.insert(gold_doc, (title_of.get(r["context"], "").replace("_", " "), r["context"].lstrip("\ufeff")))
            gold_doc += 1
        items.append({"passages": passages, "golds": golds if not no_oracle else [], "doc": gold_doc,
                      "question": r["question"]})
        if len(items) >= n:
            break
    return items


def eval_rc(model, tok, task: str, n: int, samples: list, fmt: str = "raft") -> dict:
    if task == "rc_short":
        path, lang = RC_SHORT_FILE, "tr"
        items = [json.loads(l) for l in open(ROOT / path, encoding="utf-8")][: n or None]
        for it in items:
            it["passages"] = [tuple(p) for p in it["passages"]]
    else:
        path, lang = RC_FILES[task]
        items = rc_items(path, lang, n)
    none_text = NO_ANSWER_TR if lang == "tr" else NO_ANSWER
    doc_word = "Belge" if lang == "tr" else "Document"
    c, skipped = Counter(), 0
    for it in items:
        if fmt == "chat":
            prompt = build_prompt(rag_user_turn(it["passages"], it["question"], lang), RAG_SYSTEM[lang])
        else:
            prompt = render(it["passages"], [(it["question"], "")], lang=lang).rstrip()
        if len(tok.encode(prompt).ids) > model.max_seq - 64:
            skipped += 1
            continue
        out = greedy(model, tok, prompt, 64, stop_at_newline=fmt == "raft").strip()
        answer = re.sub(rf"\s*\((?:{doc_word}|Belgeler|Documents)[^)]*\)\s*$", "", out).strip()
        cited = [int(x) for x in re.findall(r"\d+", out[len(answer):])]
        says_none = _norm(none_text)[:20] in _norm(out)
        if it["golds"]:
            c["answerable"] += 1
            c["exact"] += max(_norm(answer) == _norm(g) for g in it["golds"])
            c["f1"] += max(_f1(answer, g) for g in it["golds"])
            c["contains"] += any(_norm(g) in _norm(answer) for g in it["golds"])
            c["doc_correct"] += it["doc"] in cited
            c["false_none"] += says_none
        else:
            c["unanswerable"] += 1
            c["none_correct"] += says_none
        samples.append({"task": task, "id": it.get("id"), "kind": it.get("kind"), "question": it["question"], "output": out,
                        "golds": it["golds"], "doc": it["doc"]})
    a, u = max(1, c["answerable"]), max(1, c["unanswerable"])
    return {"n_answerable": c["answerable"], "n_unanswerable": c["unanswerable"], "skipped_long": skipped,
            "exact": round(c["exact"] / a, 3), "f1": round(c["f1"] / a, 3), "contains": round(c["contains"] / a, 3),
            "doc_correct": round(c["doc_correct"] / a, 3), "false_none": round(c["false_none"] / a, 3),
            "none_correct": round(c["none_correct"] / u, 3)}


# --- alan bazında kayıp ----------------------------------------------------------------------------

@torch.inference_mode()
def eval_loss(model, n: int, ctx: int = 1024) -> dict:
    rng = np.random.default_rng(0)
    out = {}
    for name, path in LOSS_FILES.items():
        data = np.memmap(ROOT / path, dtype=np.uint16, mode="r")
        starts = rng.choice(len(data) - ctx - 1, size=n, replace=False)
        total = 0.0
        for i in range(0, n, 8):
            b = torch.stack([torch.from_numpy(np.array(data[s:s + ctx + 1], dtype=np.int64)) for s in starts[i:i + 8]])
            logits = model(b[:, :-1])
            logits = logits[0] if isinstance(logits, tuple) else logits
            total += torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                                                       b[:, 1:].reshape(-1), reduction="sum").item()
        out[name] = round(total / (n * ctx), 4)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tasks", nargs="+", default=["tools", "rc_short", "rc_tr", "rc_en", "loss"])
    parser.add_argument("--n", type=int, default=100, help="Okuma görevlerinde soru, kayıpta 1024'lük parça sayısı")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--rc-format", choices=["raft", "chat"], default="raft",
                        help="raft: ön eğitim biçimi (taban model), chat: sohbet biçimi (ince ayarlı model)")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--out", default="runs/eval")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    model, ckpt = load_model(ROOT / args.checkpoint)
    tok = Tokenizer.from_file(str(ROOT / "data/processed/tokenizer_bpe_v2.json"))
    tag = args.tag or Path(args.checkpoint).stem
    result = {"checkpoint": args.checkpoint, "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
              "step": ckpt.get("step"), "tokens_seen": ckpt.get("tokens_seen"), "rc_format": args.rc_format}
    out = ROOT / args.out
    res_path, samples_path = out / f"skills_{tag}.json", out / f"skills_{tag}_samples.jsonl"
    old_samples = []
    if res_path.exists():  # yalnız seçilen görevler yeniden ölçülür, diğer sonuçlar korunur
        result = json.loads(res_path.read_text(encoding="utf-8")) | result
    if samples_path.exists():
        old_samples = [json.loads(l) for l in open(samples_path, encoding="utf-8")]
        old_samples = [x for x in old_samples if x.get("task") not in args.tasks]
    samples = []
    for task in args.tasks:
        t0 = time.time()
        if task in ("tools", "tools_constrained"):
            result[task] = eval_tools(model, tok, 0, samples, constrained=task == "tools_constrained")
        elif task in RC_FILES or task == "rc_short":
            n = 0 if task == "rc_short" else args.n  # sabit setin tamamı
            result[task] = eval_rc(model, tok, task, n, samples, args.rc_format) | {"format": args.rc_format}
        elif task == "loss":
            result[task] = eval_loss(model, args.n)
        else:
            raise SystemExit(f"Bilinmeyen görev: {task}")
        print(f"{task} ({time.time() - t0:.0f} sn): {json.dumps(result[task], ensure_ascii=False)}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(samples_path, "w", encoding="utf-8") as f:
        for s in old_samples + samples:
            f.write(json.dumps(s, ensure_ascii=False, default=str) + "\n")
    print(f"Yazıldı: {res_path}")


if __name__ == "__main__":
    main()
