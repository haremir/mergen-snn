import json
import sys
from pathlib import Path

import pytest

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "scripts"))

from mergen.datagen import client as c
from mergen.datagen import tasks as t


class FakeResponse:
    def __init__(self, content, cost=0.01):
        self.status_code = 200
        self._data = {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 100, "completion_tokens": 200, "cost": cost}}

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


class FakeSession:
    def __init__(self, content, cost=0.01):
        self.content, self.cost, self.bodies = content, cost, []

    def post(self, url, headers, data, timeout):
        self.bodies.append(json.loads(data))
        return FakeResponse(self.content, self.cost)


def test_whitelist_blocks_unlicensed_models():
    for bad in ("google/gemma-3-27b-it", "meta-llama/llama-3.3-70b-instruct", "anthropic/claude-sonnet-4", "openai/gpt-4o"):
        with pytest.raises(ValueError):
            c.check_model(bad)
    assert "MIT" in c.check_model("deepseek/deepseek-v4.1-flash-1017:batch")


def test_budget_stops_calls():
    spend = c.Spend(budget_usd=0.02)
    session = FakeSession("merhaba", cost=0.015)
    client = c.OpenRouter("qwen/qwen4-35b-a3b", spend, session=session)
    client.chat([{"role": "user", "content": "x"}])
    client.chat([{"role": "user", "content": "x"}])
    with pytest.raises(c.BudgetExceeded):
        client.chat([{"role": "user", "content": "x"}])
    assert session.bodies[0]["provider"] == {"data_collection": "deny"}


def test_parsers():
    spec = {"task": "cs_qa", "lang": "tr", "i": 0}
    rows = t.parse_qa_list(spec, '```json\n[{"user": "Yığın nedir?", "assistant": "Son giren ilk çıkar mantığıyla çalışan bir veri yapısıdır."}]\n```')
    assert rows[0]["system"] == t.DEFAULT_SYSTEM and rows[0]["history"] == []
    dialog = '{"turns": [{"user": "Selam!", "assistant": "Selam, nasılsın?"}, {"user": "İyiyim", "assistant": "Çok sevindim, ne öğrenmek istersin?"}]}'
    spec = {"task": "persona", "lang": "tr", "card": "Sen Bit'sin.", "i": 1}
    row = t.parse_persona(spec, dialog)[0]
    assert row["system"] == "Sen Bit'sin." and row["history"] == [["Selam!", "Selam, nasılsın?"]] and row["user"] == "İyiyim"
    with pytest.raises(ValueError):
        t.parse_smalltalk({"task": "smalltalk", "lang": "en", "i": 0}, '{"turns": [{"user": "a", "assistant": "Çok güzel, değil mi? Şöyle ğüş"}]}')


def test_code_must_pass_its_tests():
    from eval_model import run_tests
    good = {"user": "kare(x) yaz", "assistant": "İşte:\n```python\ndef kare(x):\n    return x * x\n```", "tests": "assert kare(3) == 9"}
    bad = dict(good, tests="assert kare(3) == 10")
    spec = {"task": "code", "lang": "tr", "i": 0}
    assert t.parse_code(spec, json.dumps(good), run_tests)[0]["tests"] == "assert kare(3) == 9"
    with pytest.raises(ValueError):
        t.parse_code(spec, json.dumps(bad), run_tests)


PASSAGES = [{"title": f"Makale {i}", "text": f"Bu {i}. makalenin pasajıdır. Kuruluş yılı {1900 + i} olarak bilinir ve şehirde önemli bir yere sahiptir."}
            for i in range(8)]


def test_specs_are_deterministic_and_prompts_build():
    for name, cfg in t.TASKS.items():
        kw = {"passages": PASSAGES} if name == "tr_rc" else {}
        a, b = cfg["specs"](5, 1, **kw), cfg["specs"](5, 1, **kw)
        assert a == b and len({t.spec_id(s) for s in a}) == 5
        assert cfg["prompt"](a[0])[0]["content"]


# ---- DeepSeek, kimlik süzgeci, araç çağırma, Türkçe pasajlı soru-cevap ----

class DeepSeekResponse(FakeResponse):
    def __init__(self, content):
        super().__init__(content)
        self._data["usage"] = {"prompt_tokens": 1000, "completion_tokens": 500, "prompt_cache_hit_tokens": 400,
                               "prompt_cache_miss_tokens": 600}


class DeepSeekSession(FakeSession):
    def post(self, url, headers, data, timeout):
        self.bodies.append(json.loads(data))
        return DeepSeekResponse(self.content)


def test_deepseek_client_disables_thinking_and_counts_cost():
    with pytest.raises(ValueError):
        c.check_model("deepseek-v4-pro", "deepseek")
    spend = c.Spend(budget_usd=1.0)
    session = DeepSeekSession('{"a": 1}')
    client = c.DeepSeek("deepseek-flash", spend, session=session)
    assert client.chat([{"role": "user", "content": "JSON"}], json_mode=True) == '{"a": 1}'
    body = session.bodies[0]
    assert body["thinking"] == {"type": "disabled"} and body["response_format"] == {"type": "json_object"}
    p = c.DEEPSEEK_PRICES["deepseek-flash"]
    assert spend.usd == pytest.approx((400 * p["hit"] + 600 * p["miss"] + 500 * p["out"]) / 1e6)


def test_identity_filter():
    assert t.identity_ok({"assistant": "Ben Mergen, sana yardım ederim."})
    for bad in ("I am DeepSeek, an AI assistant.", "Ben OpenAI tarafından geliştirildim", "我是助手", "As a large language model trained by X"):
        assert not t.identity_ok({"assistant": bad})


def test_tools_validate_and_execute():
    from mergen.datagen import tools as T
    state = {"distance_cm": 50, "battery": 80}
    assert T.execute(T.validate_call({"name": "calculator", "arguments": {"expression": "(3+4)*2^3"}}, ["calculator"]), state) == {"result": 56}
    assert T.calculator("2**1000")["error"]
    assert T.convert_units(100, "C", "F") == {"value": 212, "unit": "F"}
    assert T.convert_units(5, "km", "mile")["value"] == pytest.approx(3.106856, abs=1e-5)
    assert T.date_diff("2026-12-25", "2027-01-01") == {"days": 7}
    assert T.weekday("2026-12-25") == {"weekday": "Friday"}
    assert "obstacle" in T.robot_move("forward", 100, state)["error"]
    assert T.robot_move("backward", 100, state)["status"] == "ok"
    for bad in ({"name": "calculator", "arguments": {}}, {"name": "rm_rf", "arguments": {}},
                {"name": "robot_turn", "arguments": {"direction": "up", "degrees": 90}},
                {"name": "calculator", "arguments": {"expression": "1", "x": 2}}):
        with pytest.raises(T.ToolError):
            T.validate_call(bad, ["calculator", "robot_turn"])


def test_tool_call_run_uses_real_results():
    spec = next(s for s in t.specs_tool_call(50, 3) if s["kind"] == "single")
    spec = dict(spec, tools=["calculator", "weekday"], focus=["calculator"], lang="tr")
    first = json.dumps({"user": "Şu işlemi hesaplar mısın: 12 çarpı 7?", "calls": [{"name": "calculator", "arguments": {"expression": "12*7"}}]})
    answers = iter([first, json.dumps({"assistant": "Sonuç 84 çıktı, başka bir işlem ister misin?"})])
    rows = t.run_tool_call(spec, lambda messages, json_mode=False: next(answers))
    msgs = rows[0]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "assistant"]
    assert json.loads(msgs[2]["content"]) == {"result": 84}
    wrong = iter([first, json.dumps({"assistant": "Sonuç 85 çıktı, başka bir işlem ister misin?"})])
    with pytest.raises(ValueError):  # uydurma sayı
        t.run_tool_call(spec, lambda messages, json_mode=False: next(wrong))
    bad_call = json.dumps({"user": "Bugün günlerden ne, söyler misin?", "calls": [{"name": "weekday", "arguments": {"date": "2026-12-25"}}]})
    with pytest.raises(ValueError):  # istenen araç değil
        t.run_tool_call(spec, lambda messages, json_mode=False: bad_call)


def test_numbers_in_handles_turkish_formats():
    assert t._numbers_in("Toplam 1.234,5 TL ve 3,25 kg") == [1234.5, 3.25]
    assert t.answer_uses_results("Yaklaşık 3,11 mil eder.", [{"value": 3.106856}])


def test_tr_rc_parse_checks_evidence_and_cites():
    spec = t.specs_tr_rc(1, 0, passages=PASSAGES)[0]
    spec = dict(spec, no_oracle=False)
    g = spec["gold"]["text"]
    year = g.split("yılı ")[1].split(" ")[0]
    good = {"qa": [{"question": "Ne zaman kurulmuş?", "answer": f"Pasaja göre {year} yılında kurulmuş.", "short_answer": year,
                    "evidence": f"Kuruluş yılı {year} olarak bilinir"},
                   {"question": "Uydurma?", "answer": "Evet, öyle söyleniyor.", "short_answer": "uydurma", "evidence": "pasajda olmayan bir cümle burada"}]}
    text = t.parse_tr_rc(spec, json.dumps(good))[0]["text"]
    assert f"Cevap: Pasaja göre {year} yılında kurulmuş. (Belge {spec['pos'] + 1})" in text
    assert "Uydurma?" not in text and text.count("Belge ") == len(spec["distractors"]) + 2
    no = t.parse_tr_rc(dict(spec, no_oracle=True), json.dumps(good))[0]["text"]
    assert g not in no and "Cevap: " + t.NO_ANSWER_TR in no


def test_wiki_passages_from_articles(tmp_path):
    from mergen.datagen.passages import MAX_CHARS, MIN_CHARS, article_passages, fetch_wiki_passages
    para = "Bu paragraf makalenin giriş bölümünden alınmış, yeterince uzun ve bilgi taşıyan bir Türkçe cümle dizisidir. " * 3
    text = "\n".join([para] * 6 + ["- liste satırı atlanır ve pasaja girmez, çünkü madde işaretiyle başlar ve kısa sayılır"])
    out = article_passages(text)
    assert 1 <= len(out) <= 2 and all(MIN_CHARS <= len(p) <= MAX_CHARS for p in out) and "liste" not in "".join(out)
    articles = [{"title": f"Makale {i}", "text": text + f" {i}"} for i in range(40)]
    n = fetch_wiki_passages(10, tmp_path / "p.jsonl", articles=articles)
    rows = [json.loads(line) for line in open(tmp_path / "p.jsonl", encoding="utf-8")]
    assert n == len(rows) == 10 and all(r["title"].startswith("Makale") for r in rows)


def test_identity_filter_allows_names_from_source_text():
    assert t.identity_ok({"text": "Frédéric Mistral ödül aldı.", "_context": "Frédéric Mistral 1904'te ödül aldı."})
    assert not t.identity_ok({"text": "Ben Mistral tarafından eğitildim.", "_context": "Kediler hakkında pasaj."})


def test_tool_specs_clarify_has_required_args_and_units():
    from mergen.datagen import tools as T
    specs = t.specs_tool_call(300, 5)
    clarify = [s for s in specs if s["kind"] == "clarify"]
    assert clarify and all(T.required_args(s["focus"][0]) and s["focus"][0] in s["tools"] for s in clarify)
    assert len({s["setting"] for s in specs}) > 10 and len({s["date"] for s in specs}) > 100
    assert T.convert_units(350, "grams", "ounces")["value"] == pytest.approx(12.345886, abs=1e-5)
    assert T.convert_units(500, "milliliters", "cups")["value"] == pytest.approx(2.113376, abs=1e-5)


SYNTH_TOOLS = [
    {"name": "get_joint_angle", "description": "Read a servo joint angle.", "parameters": {"type": "object",
     "properties": {"joint": {"type": "string", "enum": ["elbow", "wrist"]}}, "required": ["joint"]}},
    {"name": "rotate_joint", "description": "Rotate a servo joint to an absolute angle in degrees.", "parameters": {"type": "object",
     "properties": {"joint": {"type": "string", "enum": ["elbow", "wrist"]}, "angle_deg": {"type": "number"}},
     "required": ["joint", "angle_deg"]}, "returns": {"angle_deg": "number"}},
]


def _synth(steps, answer, kind="sequential"):
    spec = {"task": "tool_call_synth", "lang": "tr", "kind": kind, "domain": "robot kolu", "i": 0}
    out = json.dumps({"tools": SYNTH_TOOLS, "user": "Dirseği şu anki açısından 3 derece ileri götürür müsün?", "steps": steps, "assistant": answer})
    return t.parse_tool_call_synth(spec, out)


def test_tool_call_synth_checks_schema_and_dependency():
    read = {"call": {"name": "get_joint_angle", "arguments": {"joint": "elbow"}}, "result": {"angle_deg": 42}}
    move = {"call": {"name": "rotate_joint", "arguments": {"joint": "elbow", "angle_deg": 45}}, "result": {"angle_deg": 45}}
    row = _synth([read, move], "Dirseği 42 dereceden 45 dereceye çevirdim.")[0]
    assert [m["role"] for m in row["messages"]] == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert all("returns" not in tool for tool in row["tools"])
    no_dep = dict(move, call={"name": "rotate_joint", "arguments": {"joint": "elbow", "angle_deg": 90}}, result={"angle_deg": 90})
    with pytest.raises(ValueError):  # ikinci çağrı ilk sonuca dayanmıyor (42 + 3 yerine 90)
        _synth([dict(read, result={"angle_deg": 42, "joint": "x"}), no_dep], "Dirseği 90 dereceye çevirdim.")
    bad_enum = dict(move, call={"name": "rotate_joint", "arguments": {"joint": "knee", "angle_deg": 45}})
    with pytest.raises(ValueError):
        _synth([read, bad_enum], "Dirseği 45 dereceye çevirdim.")
    with pytest.raises(ValueError):  # senaryo tek çağrı istiyor
        _synth([read, move], "Dirseği 45 dereceye çevirdim.", kind="single")
