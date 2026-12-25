"""Okuma-anlama setlerinin RAFT biçimine çevrilmesi ve ön eğitim derleyicisine bağlanması."""

import random
import re

import pyarrow as pa
import pyarrow.parquet as pq

from mergen.data import pretrain_v4 as pv
from mergen.data import reading_comprehension as rc


def squad_rows(n_ctx=8, q_per_ctx=2):
    rows = []
    for c in range(n_ctx):
        ctx = f"Passage {c} says the secret number of item {c} is {100 + c}."
        for q in range(q_per_ctx):
            ans = {"text": [str(100 + c)], "answer_start": [0]} if q == 0 else {"text": [], "answer_start": []}
            rows.append({"id": f"{c}-{q}", "title": f"Item_{c}", "context": ctx,
                         "question": f"What is the number of item {c}? ({q})", "answers": ans})
    return rows


def parse(text):
    docs = re.findall(r"Document (\d+):[^\n]*\n([^\n]*)", text)
    answers = re.findall(r"Answer: (.*)", text)
    return {int(n): body for n, body in docs}, answers


def test_squad_groups_questions_by_passage():
    groups = rc.squad_groups(squad_rows())
    assert len(groups) == 8 and all(len(g["qas"]) == 2 for g in groups)
    assert groups[0]["passage"][0] == "Item 0" and groups[0]["qas"][1][1] is None


def test_cited_document_contains_answer_and_no_oracle_has_no_answer():
    texts = rc.build_texts("squad", squad_rows(n_ctx=40), seed="t")
    assert len(texts) == 40
    no_oracle = 0
    for t in texts:
        docs, answers = parse(t)
        assert 2 <= len(docs) <= 5
        if answers[0] == rc.NO_ANSWER:
            no_oracle += 1
            assert all(a == rc.NO_ANSWER for a in answers)
            asked = int(re.search(r"item (\d+)\?", t).group(1))
            assert all(str(100 + asked) not in body for body in docs.values())
        else:
            num, cited = re.match(r"(\d+) \(Document (\d+)\)", answers[0]).groups()
            assert num in docs[int(cited)]
            assert answers[1] == rc.NO_ANSWER  # SQuAD v2 cevapsız sorusu
    assert 0 < no_oracle < 40


def test_build_texts_is_deterministic():
    rows = squad_rows()
    assert rc.build_texts("squad", rows, "s") == rc.build_texts("squad", rows, "s")
    assert rc.build_texts("squad", rows, "s") != rc.build_texts("squad", rows, "other")


def test_hotpot_cites_all_supporting_paragraphs():
    titles = [f"T{i}" for i in range(10)]
    row = {"question": "Which came first, T2 or T7?", "answer": "T2",
           "supporting_facts": {"title": ["T2", "T7"], "sent_id": [0, 0]},
           "context": {"title": titles, "sentences": [[f"{t} is paragraph {t}.", " More."] for t in titles]}}
    rng = random.Random(0)
    seen_gold = False
    for _ in range(30):
        t = rc.hotpot_texts([row], rng)[0]
        heads = dict(re.findall(r"Document (\d+): (T\d)", t))
        answer = re.search(r"Answer: (.*)", t).group(1)
        if answer == rc.NO_ANSWER:
            assert "T2" not in heads.values() and "T7" not in heads.values()
            continue
        seen_gold = True
        nums = sorted(int(n) for n, title in heads.items() if title in {"T2", "T7"})
        assert answer == f"T2 (Documents {nums[0]} and {nums[1]})"
        assert len(heads) == 2 + rc.HOTPOT_DISTRACTORS
    assert seen_gold


def test_boolq_and_drop_answers():
    boolq = [{"question": "is water wet", "answer": True, "passage": f"Passage {i}."} for i in range(5)]
    t = rc.build_texts("boolq", boolq, "b")
    assert all(re.search(r"Question: Is water wet\?\nAnswer: (Yes \(Document \d\)|" + re.escape(rc.NO_ANSWER) + ")", x)
               for x in t)
    drop = [{"passage": f"P{i} text.", "question": "Who scored?",
             "answers_spans": {"spans": ["Hanson", "Hanson", "Barth"], "types": ["span"] * 3}} for i in range(5)]
    answers = [a for x in rc.build_texts("drop", drop, "d") for a in re.findall(r"Answer: (.*)", x)]
    assert any(a.startswith("Hanson, Barth (Document") for a in answers)


def test_rc_source_feeds_collect(tmp_path, monkeypatch):
    """rc kaynağı yerel parquet'i satır grubu satır grubu okur; validation dosyaları atlanır."""
    d = tmp_path / "squad"
    d.mkdir()
    table = pa.Table.from_pylist(squad_rows(n_ctx=12))
    pq.write_table(table, d / "train-00000-of-00001.parquet", row_group_size=8)
    pq.write_table(table, d / "validation-00000-of-00001.parquet")
    src = pv.Source("rc_test", 10_000_000, "test", str(d), kind="rc",
                    unit_fn=lambda rows, seed: rc.build_texts("squad", rows, seed))
    files = pv.list_files(src)
    assert len(files) == 1 and "train" in files[0]
    units = list(pv.iter_units(src, files[0], 0))
    assert [u for u, _ in units] == [0, 1, 2]
    assert all(t.startswith("Document 1:") for _, texts in units for t in texts)
    assert list(pv.iter_units(src, files[0], 2))[0][0] == 2
