"""Pasajlı okuma-anlama setlerini RAFT biçimli ön eğitim metnine çevirir (K40, HAFIZA 6.11).

Her örnek: karışık sırada belgeler (doğru belge + çeldiriciler), ardından aynı belgeler
üzerine bir veya birkaç soru-cevap. Cevap, dayandığı belgenin numarasını verir. Örneklerin
NO_ORACLE_RATE kadarında doğru belge çıkarılır ve cevap NO_ANSWER olur: model bilgiyi
ağırlıklarından uydurmak yerine bağlamda olmadığını söylemeyi öğrenir (K38).

Kaynaklar (`data/raw/rc/`, lisanslar docs/VERI.md): SQuAD v2, HotpotQA (distractor),
DROP, BoolQ. Biçim İngilizce; Türkçe pasajlı soru-cevap üretimle gelir (`datagen/tasks.py`
`tr_rc`) ve aynı biçimi Türkçe etiketlerle kullanır (Belge / Soru / Cevap).

    Document 1: <başlık>
    <metin>

    Document 2: ...

    Question: ...
    Answer: <cevap> (Document 2)
"""

import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

NO_ANSWER = "The documents do not contain the answer."
NO_ANSWER_TR = "Belgelerde bu sorunun cevabı yok."
LABELS = {"en": ("Document", "Documents", "and", "Question", "Answer"),
          "tr": ("Belge", "Belge", "ve", "Soru", "Cevap")}
NO_ORACLE_RATE = 0.2
DISTRACTORS = (2, 4)          # tek pasajlı setlerde çeldirici sayısı aralığı
HOTPOT_DISTRACTORS = 4        # HotpotQA'nın 8 çeldiricisinden alınan en çok sayı
YES_NO = {"yes", "no"}

Passage = Tuple[str, str]               # (başlık, metin); başlık boş olabilir
QA = Tuple[str, Optional[str]]          # (soru, cevap); cevap None = belgede yok


def _cite(nums: Sequence[int], lang: str = "en") -> str:
    one, many, conj = LABELS[lang][:3]
    nums = sorted(nums)
    if len(nums) == 1:
        return f"({one} {nums[0]})"
    return f"({many} {', '.join(map(str, nums[:-1]))} {conj} {nums[-1]})"


def render(passages: Sequence[Passage], qas: Sequence[Tuple[str, str]], lang: str = "en") -> str:
    doc, _, _, question, answer = LABELS[lang]
    docs = []
    for i, (title, text) in enumerate(passages, 1):
        head = f"{doc} {i}: {title}" if title else f"{doc} {i}:"
        docs.append(f"{head}\n{text.strip()}")
    turns = [f"{question}: {q.strip()}\n{answer}: {a}" for q, a in qas]
    return "\n\n".join(docs) + "\n\n" + "\n\n".join(turns)


def _mentions(text: str, answers: Sequence[Optional[str]]) -> bool:
    low = text.lower()
    return any(a and a.lower() not in YES_NO and len(a) >= 3 and a.lower() in low for a in answers)


def single_passage_texts(groups: List[dict], rng: random.Random) -> List[str]:
    """groups: {"passage": (başlık, metin), "qas": [(soru, cevap|None)]}; çeldiriciler diğer gruplardan."""
    out = []
    for i, g in enumerate(groups):
        others = [j for j in range(len(groups)) if j != i and groups[j]["passage"][1] != g["passage"][1]]
        if not others:
            continue
        answers = [a for _, a in g["qas"]]
        no_oracle = rng.random() < NO_ORACLE_RATE
        if no_oracle:
            others = [j for j in others if not _mentions(groups[j]["passage"][1], answers)]
            if not others:
                no_oracle, others = False, [j for j in range(len(groups)) if j != i]
        k = min(rng.randint(*DISTRACTORS), len(others))
        passages = [groups[j]["passage"] for j in rng.sample(others, k)]
        if no_oracle:
            qas = [(q, NO_ANSWER) for q, _ in g["qas"]]
        else:
            pos = rng.randint(0, len(passages))
            passages.insert(pos, g["passage"])
            cite = _cite([pos + 1])
            qas = [(q, f"{a} {cite}" if a else NO_ANSWER) for q, a in g["qas"]]
        out.append(render(passages, qas))
    return out


def _group_consecutive(rows: List[dict], key: Callable[[dict], str], make: Callable[[dict], Optional[QA]],
                       title: Callable[[dict], str]) -> List[dict]:
    """Aynı pasaja ait ardışık satırları tek grupta topla (SQuAD ve DROP pasaja göre sıralı)."""
    groups: List[dict] = []
    for r in rows:
        qa = make(r)
        if qa is None:
            continue
        ctx = key(r)
        if groups and groups[-1]["passage"][1] == ctx:
            groups[-1]["qas"].append(qa)
        else:
            groups.append({"passage": (title(r), ctx), "qas": [qa]})
    return groups


def squad_groups(rows: List[dict]) -> List[dict]:
    def make(r):
        texts = (r.get("answers") or {}).get("text") or []
        return (r["question"], texts[0].strip() if texts else None)
    return _group_consecutive(rows, lambda r: r["context"], make, lambda r: (r.get("title") or "").replace("_", " "))


def drop_groups(rows: List[dict]) -> List[dict]:
    def make(r):
        spans = [s.strip() for s in ((r.get("answers_spans") or {}).get("spans") or []) if s and s.strip()]
        return (r["question"], ", ".join(dict.fromkeys(spans))) if spans else None
    return _group_consecutive(rows, lambda r: r["passage"], make, lambda r: "")


def boolq_groups(rows: List[dict]) -> List[dict]:
    return [{"passage": ("", r["passage"]), "qas": [(r["question"].strip().capitalize() + "?",
                                                    "Yes" if r["answer"] else "No")]} for r in rows]


def hotpot_texts(rows: List[dict], rng: random.Random) -> List[str]:
    """HotpotQA distractor: destekleyen paragraflar + kendi çeldiricileri; cevap tüm destekleyenleri gösterir."""
    out = []
    for r in rows:
        ctx = r["context"]
        paras = [(t, "".join(s).strip()) for t, s in zip(ctx["title"], ctx["sentences"])]
        gold_titles = set(r["supporting_facts"]["title"])
        gold = [p for p in paras if p[0] in gold_titles]
        distract = [p for p in paras if p[0] not in gold_titles]
        if not gold:
            continue
        answer = r["answer"].strip()
        no_oracle = rng.random() < NO_ORACLE_RATE
        if no_oracle:
            distract = [p for p in distract if not _mentions(p[1], [answer])]
        passages = rng.sample(distract, min(HOTPOT_DISTRACTORS, len(distract)))
        if no_oracle and passages:
            out.append(render(passages, [(r["question"], NO_ANSWER)]))
            continue
        passages = passages + gold
        rng.shuffle(passages)
        nums = [i + 1 for i, p in enumerate(passages) if p[0] in gold_titles]
        out.append(render(passages, [(r["question"], f"{answer.capitalize() if answer.lower() in YES_NO else answer} {_cite(nums)}")]))
    return out


FORMATS: Dict[str, Callable[[List[dict], random.Random], List[str]]] = {
    "squad": lambda rows, rng: single_passage_texts(squad_groups(rows), rng),
    "drop": lambda rows, rng: single_passage_texts(drop_groups(rows), rng),
    "boolq": lambda rows, rng: single_passage_texts(boolq_groups(rows), rng),
    "hotpot": hotpot_texts,
}


def build_texts(fmt: str, rows: List[dict], seed: str) -> List[str]:
    """Bir satır grubundan RAFT biçimli metinler; aynı tohumla her zaman aynı çıktı."""
    return FORMATS[fmt](rows, random.Random(seed))
