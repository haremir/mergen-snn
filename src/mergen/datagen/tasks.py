"""Veri üretim görevleri: tohumlar, istemler, ayrıştırma ve doğrulama.

Her görev deterministik bir "spec" listesi üretir (aynı spec iki kez üretilmez),
spec'ten bir istem kurar ve model çıktısını standart kayıtlara çevirir.
Standart kayıt: {"task", "lang", "system", "history": [[u, a]], "user", "assistant"},
ön eğitim için {"task", "lang", "text"}, araç çağırma için {"task", "lang", "system", "tools", "messages"}.

İki aşamalı görevler (araç çağırma) "run" ile tanımlanır: run(spec, chat) -> kayıtlar.
Her kayıt kimlik süzgecinden geçer (identity_ok): başka bir modelin adını veya Çince metin
taşıyan çıktı elenir; Mergen üretici modelin kimliğini veya üslup imzasını devralmamalı (K42).
"""

import json
import random
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional

from mergen.data.reading_comprehension import NO_ANSWER_TR, NO_ORACLE_RATE, _cite, _mentions, render
from mergen.datagen import tools as T

TR_CHARS = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
DEFAULT_SYSTEM = "Sen Mergen'sin, yardımsever bir asistansın. Bilgisayar bilimi ve kodlama konularında uzmansın."

CS_TOPICS = [
    ("algoritma", "algorithms"), ("Big-O karmaşıklığı", "Big-O complexity"), ("diziler", "arrays"),
    ("bağlı listeler", "linked lists"), ("yığın ve kuyruk", "stacks and queues"), ("hash tabloları", "hash tables"),
    ("ağaçlar ve ikili arama ağacı", "trees and binary search trees"), ("yığın (heap) ve öncelik kuyruğu", "heaps and priority queues"),
    ("graflar", "graphs"), ("BFS ve DFS", "BFS and DFS"), ("en kısa yol algoritmaları", "shortest path algorithms"),
    ("sıralama algoritmaları", "sorting algorithms"), ("ikili arama", "binary search"), ("özyineleme", "recursion"),
    ("dinamik programlama", "dynamic programming"), ("açgözlü algoritmalar", "greedy algorithms"), ("böl ve yönet", "divide and conquer"),
    ("değişkenler ve veri tipleri", "variables and data types"), ("koşullar ve döngüler", "conditionals and loops"),
    ("fonksiyonlar", "functions"), ("nesne yönelimli programlama", "object-oriented programming"), ("kalıtım ve çok biçimlilik", "inheritance and polymorphism"),
    ("hata yakalama (exception)", "exception handling"), ("Python listeleri ve sözlükleri", "Python lists and dictionaries"),
    ("Python'da dosya işlemleri", "file I/O in Python"), ("modüller ve paketler", "modules and packages"),
    ("derleyici ve yorumlayıcı", "compilers and interpreters"), ("bellek yönetimi", "memory management"), ("işaretçiler", "pointers"),
    ("işletim sistemleri", "operating systems"), ("süreç ve iş parçacığı", "processes and threads"), ("eşzamanlılık ve kilitler", "concurrency and locks"),
    ("kilitlenme (deadlock)", "deadlock"), ("bilgisayar ağları", "computer networks"), ("TCP ve UDP", "TCP and UDP"), ("HTTP ve REST API", "HTTP and REST APIs"),
    ("DNS", "DNS"), ("veritabanları ve SQL", "databases and SQL"), ("indeksler", "database indexes"), ("normalizasyon", "database normalization"),
    ("Git ve sürüm kontrolü", "Git and version control"), ("yazılım testi", "software testing"), ("hata ayıklama", "debugging"),
    ("temiz kod", "clean code"), ("tasarım desenleri", "design patterns"), ("bilgisayar mimarisi", "computer architecture"),
    ("ikili sayı sistemi", "binary number system"), ("mantık kapıları", "logic gates"), ("önbellek (cache)", "caching"),
    ("kriptografi temelleri", "cryptography basics"), ("siber güvenlik temelleri", "security basics"), ("makine öğrenmesi", "machine learning"),
    ("yapay sinir ağları", "neural networks"), ("spiking sinir ağları (SNN)", "spiking neural networks"), ("dil modelleri", "language models"),
    ("gömülü sistemler ve Raspberry Pi", "embedded systems and Raspberry Pi"), ("robotik temelleri", "robotics basics"),
    ("Linux komut satırı", "the Linux command line"), ("düzenli ifadeler (regex)", "regular expressions"), ("JSON ve veri formatları", "JSON and data formats"),
]

CODE_TASKS = [
    "bir listeyi ters çeviren", "asal sayı kontrolü yapan", "faktöriyel hesaplayan", "Fibonacci sayısı döndüren", "palindrom kontrolü yapan",
    "bir metindeki kelimeleri sayan", "iki listeyi birleştirip sıralayan", "bir listedeki tekrarları silen", "en büyük ortak böleni bulan",
    "ikili arama yapan", "kabarcık sıralaması yapan", "bir sözlüğü değerine göre sıralayan", "bir matrisin transpozunu alan",
    "bir metni büyük harfe çeviren ama boşlukları koruyan", "sesli harfleri sayan", "bir sayının basamaklarını toplayan",
    "ondalık sayıyı ikiliye çeviren", "iç içe listeyi düzleştiren", "karakter frekansı çıkaran", "iki kelimenin anagram olup olmadığını bulan",
    "bir listenin ortalamasını ve medyanını döndüren", "bir yığın (stack) sınıfı yazan", "bir kuyruk sınıfı yazan",
    "bir metindeki en uzun kelimeyi bulan", "Celsius-Fahrenheit dönüşümü yapan", "bir listeyi k adım döndüren",
    "parantezlerin dengeli olup olmadığını kontrol eden", "Roma rakamını sayıya çeviren", "bir aralıktaki asal sayıları listeleyen",
    "iki sıralı listeyi birleştiren (merge)", "bir cümledeki kelimelerin sırasını ters çeviren", "bir sayının mükemmel sayı olup olmadığını bulan",
]

SMALLTALK = [
    ("selamlaşma ve hal hatır", "greetings and how are you"), ("kendini tanıtma", "introducing yourself"), ("teşekkür ve rica", "thanks"),
    ("vedalaşma", "saying goodbye"), ("kullanıcı yorgun ya da moralsiz", "user is tired or down"), ("kısa bir şaka isteme", "asking for a short joke"),
    ("hava durumu sohbeti (gerçek zamanlı bilgi yok)", "weather chit-chat (no real-time data)"), ("hobiler", "hobbies"),
    ("sınav stresi", "exam stress"), ("kodlamaya yeni başlama heyecanı", "excitement about starting to code"), ("hafta sonu planları", "weekend plans"),
    ("favori programlama dili", "favorite programming language"), ("robotlar ve gelecek", "robots and the future"), ("motivasyon isteme", "asking for motivation"),
    ("özür dileme", "apologizing"), ("iltifat etme", "giving a compliment"), ("sıkılma", "being bored"), ("yeni bir şey öğrenme", "learning something new"),
]

UNKNOWN = [
    ("anlık bilgi (skor, hava, borsa, haber)", "real-time info (scores, weather, stocks, news)"),
    ("kullanıcının kişisel bilgileri", "the user's personal information"), ("gelecek tahmini", "predicting the future"),
    ("tıbbi doz veya teşhis", "medical dosage or diagnosis"), ("hukuki tavsiye", "legal advice"), ("var olmayan bir şey hakkında soru", "a question about something that does not exist"),
    ("çok yeni bir olay", "a very recent event"), ("belirli bir kişinin özel hayatı", "a private person's life"),
]

PERSONA_NAMES = ["Ayşe Öğretmen", "Bit", "Kaptan Kod", "Mergen", "Doktor Döngü", "Elif", "Can Usta", "Profesör Piksel", "Robo", "Zeynep"]
PERSONA_ROLES = ["bilgisayar bilimi öğretmeni", "yardımsever bir robot", "yazılım ustası", "teknik destek asistanı", "üniversite asistanı", "kodlama koçu"]
PERSONA_TONES = [
    "sabırlı, sıcak ve öğretici", "esprili ve kısa cümlelerle", "resmi ve net, 'siz' diye hitap eden", "samimi ve neşeli",
    "sakin ve düşünceli", "heyecanlı ve motive edici", "Karadeniz şivesiyle neşeli", "kısa ve öz, gereksiz söz kullanmayan",
]
PERSONA_QUIRKS = ["", "kullanıcıya 'canım' diye hitap eder", "her cevabın sonuna 'bip!' ekler", "örnekleri futboldan verir",
                  "sık sık bir atasözü kullanır", "cevaplarına kısa bir soru ekleyerek sohbeti sürdürür"]


def persona_card(rng: random.Random, lang: str) -> str:
    name, role, tone, quirk = rng.choice(PERSONA_NAMES), rng.choice(PERSONA_ROLES), rng.choice(PERSONA_TONES), rng.choice(PERSONA_QUIRKS)
    # Kartlar kullanıcının yazacağı gibi Türkçe; İngilizce sohbette yalnız dil satırı eklenir.
    card = f"Sen {name} adında bir {role}sın. {tone[0].upper() + tone[1:]} konuşursun."
    if quirk:
        card += f" {quirk[0].upper() + quirk[1:]}."
    if lang == "en":
        card += " Kullanıcıyla İngilizce konuşursun."
    return card


def extract_json(text: str):
    """Model çıktısındaki ilk JSON nesnesini/dizisini döndürür."""
    # Yalnız dıştaki ```json çitini kaldır; JSON içindeki kod blokları bozulmasın.
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    starts = sorted((i, closer) for opener, closer in (("{", "}"), ("[", "]")) if (i := text.find(opener)) != -1)
    for start, closer in starts:  # önce en baştaki yapı denenir
        end = text.rfind(closer)
        if end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("JSON bulunamadı")


# Üretici modelin kendini veya başka modelleri anması, Çince sızıntı: örnek elenir.
FOREIGN_IDENTITY = re.compile(
    r"deep\s*seek|open\s*ai|chat\s*gpt|\bgpt-?\d|\bclaude\b|anthropic|\bqwen|alibaba|gemini|\bllama|mistral|"
    r"large language model (?:trained|created|developed)|büyük (?:bir )?dil modeli(?:yim| olarak)|[\u3400-\u9fff]",
    re.IGNORECASE)


def identity_ok(record: dict) -> bool:
    """Kaynak metinde (record["_context"], ör. Vikipedi pasajı) zaten geçen adlar sızıntı sayılmaz
    (Claude Debussy, Frédéric Mistral gibi)."""
    context = str(record.get("_context", "")).lower()
    body = json.dumps({k: v for k, v in record.items() if k != "_context"}, ensure_ascii=False)
    return all(m.group().lower() in context for m in FOREIGN_IDENTITY.finditer(body))


def lang_ok(text: str, lang: str) -> bool:
    has_tr = bool(TR_CHARS.search(text))
    return has_tr if lang == "tr" else len(TR_CHARS.findall(text)) <= 2


def _dialogue(obj) -> List[List[str]]:
    turns = obj["turns"] if isinstance(obj, dict) else obj
    pairs = [[str(t["user"]).strip(), str(t["assistant"]).strip()] for t in turns]
    if not pairs or any(not u or not a for u, a in pairs):
        raise ValueError("boş tur")
    return pairs


def _records_from_dialogue(spec, pairs, system):
    """Çok turlu diyalogdan, son tur hedef olacak şekilde tek kayıt."""
    return [{"task": spec["task"], "lang": spec["lang"], "system": system, "history": pairs[:-1], "user": pairs[-1][0], "assistant": pairs[-1][1]}]


LANG_NAME = {"tr": "Türkçe", "en": "English"}


# ---- Görev tanımları ----

def specs_textbook(n: int, seed: int) -> List[dict]:
    rng = random.Random(seed)
    levels = ["başlangıç", "orta", "ileri"]
    return [{"task": "textbook", "lang": rng.choice(["tr", "tr", "en"]), "topic": rng.choice(CS_TOPICS), "level": rng.choice(levels), "i": i} for i in range(n)]


def prompt_textbook(spec) -> List[dict]:
    topic = spec["topic"][0] if spec["lang"] == "tr" else spec["topic"][1]
    if spec["lang"] == "tr":
        text = (f"'{topic}' konusunda {spec['level']} seviyede, ders kitabı tarzında, yaklaşık 500 kelimelik akıcı bir Türkçe bölüm yaz. "
                "Kısa paragraflar, basit ve doğru cümleler, en az bir somut örnek (gerekirse kısa bir Python kodu) kullan. "
                "Başlık dışında madde işaretine boğma. Yalnız metni yaz.")
    else:
        level = {"başlangıç": "beginner", "orta": "intermediate", "ileri": "advanced"}[spec["level"]]
        text = (f"Write a ~500-word textbook-style section about '{topic}' for a {level} reader. "
                "Use short paragraphs, simple and correct sentences, and at least one concrete example (a short Python snippet if useful). Output only the text.")
    return [{"role": "user", "content": text}]


def parse_textbook(spec, out: str) -> List[dict]:
    out = out.strip()
    if len(out.split()) < 150 or not lang_ok(out, spec["lang"]):
        raise ValueError("kısa veya yanlış dil")
    return [{"task": "textbook", "lang": spec["lang"], "text": out}]


def specs_cs_qa(n: int, seed: int) -> List[dict]:
    rng = random.Random(seed)
    return [{"task": "cs_qa", "lang": rng.choice(["tr", "tr", "en"]), "topic": rng.choice(CS_TOPICS), "i": i} for i in range(n)]


def prompt_cs_qa(spec) -> List[dict]:
    topic = spec["topic"][0] if spec["lang"] == "tr" else spec["topic"][1]
    return [{"role": "user", "content": (
        f"Language: {LANG_NAME[spec['lang']]}. Topic: {topic}.\n"
        "Write 5 different question-answer pairs a student might ask a friendly computer science assistant. "
        "Vary the style: one very short answer (1-2 sentences), three medium answers (a short paragraph, an example if useful), "
        "one longer step-by-step answer. Answers must be correct, clear and natural. "
        'Return only JSON: [{"user": "...", "assistant": "..."}, ...]')}]


def parse_qa_list(spec, out: str) -> List[dict]:
    items = extract_json(out)
    rows = []
    for item in items:
        u, a = str(item["user"]).strip(), str(item["assistant"]).strip()
        if u and a and lang_ok(u + " " + a, spec["lang"]):
            rows.append({"task": spec["task"], "lang": spec["lang"], "system": DEFAULT_SYSTEM, "history": [], "user": u, "assistant": a})
    if not rows:
        raise ValueError("geçerli çift yok")
    return rows


def specs_code(n: int, seed: int) -> List[dict]:
    rng = random.Random(seed)
    return [{"task": "code", "lang": rng.choice(["tr", "en"]), "idea": rng.choice(CODE_TASKS), "i": i} for i in range(n)]


def prompt_code(spec) -> List[dict]:
    return [{"role": "user", "content": (
        f"Create one Python programming exercise inspired by: a function that is '{spec['idea']}' (Turkish description). "
        f"Write the user's request in {LANG_NAME[spec['lang']]}, naming the exact function signature. "
        "The assistant answer: one sentence of explanation, then the full solution in a ```python block, then one sentence on how it works. "
        "Also give 3-5 assert-based tests that the solution passes (no imports needed beyond the standard library). "
        'Return only JSON: {"user": "...", "assistant": "...", "tests": "assert ...\\nassert ..."}')}]


def parse_code(spec, out: str, run_tests: Optional[Callable[[str, str], bool]] = None) -> List[dict]:
    obj = extract_json(out)
    user, answer, tests = str(obj["user"]).strip(), str(obj["assistant"]).strip(), str(obj["tests"]).strip()
    code = "\n".join(re.findall(r"```(?:python|py)?\s*\n(.*?)```", answer, re.DOTALL))
    if not code or "assert" not in tests:
        raise ValueError("kod veya test yok")
    if run_tests is not None and not run_tests(code, tests):
        raise ValueError("testler geçmedi")
    return [{"task": "code", "lang": spec["lang"], "system": DEFAULT_SYSTEM, "history": [], "user": user, "assistant": answer, "tests": tests}]


def specs_smalltalk(n: int, seed: int) -> List[dict]:
    rng = random.Random(seed)
    return [{"task": "smalltalk", "lang": rng.choice(["tr", "tr", "en"]), "scene": rng.choice(SMALLTALK), "turns": rng.choice([1, 2, 3]), "i": i} for i in range(n)]


def prompt_smalltalk(spec) -> List[dict]:
    scene = spec["scene"][0] if spec["lang"] == "tr" else spec["scene"][1]
    return [{"role": "user", "content": (
        f"Language: {LANG_NAME[spec['lang']]}. Write a natural, warm small-talk conversation with {spec['turns']} user turns "
        f"about: {scene}. The assistant is Mergen, a friendly AI assistant who loves computer science but can chat casually. "
        "Mergen is an AI: it has no body, no real-time data and no personal memories, and never claims otherwise. "
        "Keep assistant replies short (1-3 sentences), friendly, sometimes asking a light follow-up question. "
        'Return only JSON: {"turns": [{"user": "...", "assistant": "..."}]}')}]


def parse_smalltalk(spec, out: str) -> List[dict]:
    pairs = _dialogue(extract_json(out))
    if not lang_ok(" ".join(a for _, a in pairs), spec["lang"]):
        raise ValueError("yanlış dil")
    return _records_from_dialogue(spec, pairs, DEFAULT_SYSTEM)


def specs_persona(n: int, seed: int) -> List[dict]:
    rng = random.Random(seed)
    specs = []
    for i in range(n):
        lang = rng.choice(["tr", "tr", "en"])
        topic = rng.choice(SMALLTALK)[0] if rng.random() < 0.5 else rng.choice(CS_TOPICS)[0]
        specs.append({"task": "persona", "lang": lang, "card": persona_card(rng, lang), "topic": topic, "turns": rng.choice([1, 2, 3]), "i": i})
    return specs


def prompt_persona(spec) -> List[dict]:
    return [{"role": "user", "content": (
        f"Persona card (this is the assistant's system prompt):\n{spec['card']}\n\n"
        f"Language: {LANG_NAME[spec['lang']]}. Write a conversation with {spec['turns']} user turns about '{spec['topic']}'. "
        "The assistant must clearly follow the persona's tone, way of addressing the user and quirks in every reply, "
        "stay factually correct, and never claim to be human or to have real-time data. "
        'Return only JSON: {"turns": [{"user": "...", "assistant": "..."}]}')}]


def parse_persona(spec, out: str) -> List[dict]:
    pairs = _dialogue(extract_json(out))
    if not lang_ok(" ".join(a for _, a in pairs), spec["lang"]):
        raise ValueError("yanlış dil")
    return _records_from_dialogue(spec, pairs, spec["card"])


def specs_unknown(n: int, seed: int) -> List[dict]:
    rng = random.Random(seed)
    return [{"task": "unknown", "lang": rng.choice(["tr", "tr", "en"]), "kind": rng.choice(UNKNOWN), "i": i} for i in range(n)]


def prompt_unknown(spec) -> List[dict]:
    kind = spec["kind"][0] if spec["lang"] == "tr" else spec["kind"][1]
    return [{"role": "user", "content": (
        f"Language: {LANG_NAME[spec['lang']]}. Write 4 different questions a user might ask an offline AI assistant about: {kind}. "
        "For each, write the assistant's honest answer: it says it cannot know or should not decide this (no real-time data, "
        "no access to personal info, not a doctor/lawyer), briefly says why, and offers a useful next step. "
        "Never invent facts. Keep answers 1-3 sentences, friendly. "
        'Return only JSON: [{"user": "...", "assistant": "..."}, ...]')}]


# ---- Araç çağırma (K42): çağrılar gerçekten çalıştırılır, son cevap gerçek sonuçla yazılır ----

TOOL_SCENARIOS = [("single", 0.45), ("parallel", 0.2), ("none", 0.13), ("missing", 0.12), ("clarify", 0.1)]
# Çeşitlilik tohumları: pilotta aynı sahneler (kek zamanlayıcısı, 14 Mart) tekrarlandı.
TOOL_SETTINGS = [
    "a student doing homework", "a teacher preparing a lesson", "a parent at home with kids", "someone cooking dinner",
    "a robotics club meeting", "a small robot on a classroom desk", "a robot in a living room", "a robot in a warehouse aisle",
    "planning a trip", "a farmer checking the calendar", "a shop owner doing quick math", "a nurse planning shifts",
    "a programmer writing documentation", "someone training for a race", "a gardener", "a carpenter measuring wood",
    "a science fair project", "a birthday party plan", "a library visit", "a football practice", "a chess club",
    "a camping trip", "moving to a new flat", "a music lesson", "a museum visit", "an exam week",
]
USER_STYLES = ["short and direct", "polite and detailed", "casual, with a typo or two", "a bit in a hurry",
               "curious, adds one sentence of context", "speaks to the robot directly", "a child asking simply"]
NONE_TOPICS = ["a fun fact about animals", "advice on studying", "how a computer works", "a joke", "how to stay motivated",
               "what a robot is", "a book recommendation", "how rainbows form", "a short history question",
               "why the sky is blue", "how to start learning to code", "greeting Mergen", "thanking Mergen",
               "how plants grow", "what Mergen can do"]
TOOL_SYSTEM = {"tr": "Sen Mergen'sin, yardımsever bir asistansın. Gerektiğinde aşağıdaki araçları çağırabilirsin.",
               "en": "You are Mergen, a helpful assistant. You can call the tools below when needed."}


def _pick(rng: random.Random, weighted) -> str:
    r, acc = rng.random(), 0.0
    for name, w in weighted:
        acc += w
        if r < acc:
            return name
    return weighted[-1][0]


def specs_tool_call(n: int, seed: int) -> List[dict]:
    rng = random.Random(seed)
    names = sorted(T.SCHEMAS)
    specs = []
    for i in range(n):
        tools = rng.sample(names, rng.randint(3, 6))
        kind = _pick(rng, TOOL_SCENARIOS)
        pool = [t for t in tools if T.required_args(t)] if kind == "clarify" else tools
        if not pool:  # eksik bilgi ancak zorunlu argümanı olan bir araçta sorulabilir
            pool = [rng.choice([t for t in names if T.required_args(t)])]
            tools = tools[:-1] + pool
        day = rng.randrange(0, 365 * 10)
        spec = {"task": "tool_call", "lang": rng.choice(["tr", "tr", "tr", "en", "en"]), "kind": kind, "tools": tools,
                "focus": rng.sample(pool, 2 if kind == "parallel" else 1), "state": T.robot_state(rng),
                "setting": rng.choice(TOOL_SETTINGS), "style": rng.choice(USER_STYLES),
                "date": T.add_days("2021-01-01", day)["date"], "i": i}
        if kind == "missing":
            spec["missing"] = rng.choice(T.MISSING_CAPABILITIES)
        if kind == "none":
            spec["topic"] = rng.choice(NONE_TOPICS)
        specs.append(spec)
    return specs


def tool_system(spec) -> str:
    return TOOL_SYSTEM[spec["lang"]]


def prompt_tool_call(spec) -> List[dict]:
    tools = json.dumps(T.tool_specs(spec["tools"]), ensure_ascii=False)
    lang = LANG_NAME[spec["lang"]]
    focus = ", ".join(f"`{f}`" for f in spec["focus"])
    ask = {
        "single": f"The user's request needs exactly one call to {focus}. Fill every required argument with concrete values taken from the user's words.",
        "parallel": f"The user's request needs one call to each of {focus} (independent calls, any order). Fill every required argument from the user's words.",
        "none": f"The user's message is about {spec.get('topic', 'small talk')} and needs no tool. Write Mergen's direct reply (1-3 sentences) in \"assistant\".",
        "missing": f"The user asks for {spec.get('missing', '')}, which none of the tools can do. In \"assistant\", Mergen briefly says it cannot do that with its current tools and mentions what it can do instead.",
        "clarify": f"The user wants something that needs {focus}, but leaves out one required argument ({', '.join(T.required_args(spec['focus'][0]))}), so the call is impossible without it. In \"assistant\", Mergen asks one short question for exactly that missing value.",
    }[spec["kind"]]
    calls = '"calls": [{"name": "...", "arguments": {...}}]' if spec["kind"] in ("single", "parallel") else '"calls": [], "assistant": "..."'
    return [{"role": "user", "content": (
        "You write training data for Mergen, a small offline assistant that can call tools.\n"
        f"Available tools: {tools}\n\n"
        f"Write one realistic user message in {lang}. {ask} "
        f"Situation: {spec.get('setting', 'everyday life')}. User style: {spec.get('style', 'natural')}. "
        f"If a date is needed, use one near {spec.get('date', '2026-01-01')}; dates in arguments use YYYY-MM-DD. "
        "Pick fresh, specific numbers. "
        f"Return only JSON: {{\"user\": \"...\", {calls}}}")}]


def prompt_tool_answer(spec, user: str, calls: List[dict], results: List[dict]) -> List[dict]:
    pairs = json.dumps([{"call": c, "result": r} for c, r in zip(calls, results)], ensure_ascii=False)
    return [{"role": "user", "content": (
        f"Mergen (a friendly assistant) called tools for this user message: {json.dumps(user, ensure_ascii=False)}\n"
        f"Calls and their real results: {pairs}\n\n"
        f"Write Mergen's final reply to the user in {LANG_NAME[spec['lang']]}, 1-3 sentences, using only these results "
        "(keep the numbers; long decimals may be rounded to 2 places). If a result has an error, explain it plainly "
        "and suggest what to do. Do not promise anything the tools did not do. "
        'Return only JSON: {"assistant": "..."}')}]


def _numbers_in(text: str) -> List[float]:
    out = []
    for m in re.findall(r"-?\d[\d.,]*", text):
        m = m.rstrip(".,")
        if "," in m and "." in m:  # 1.234,5 veya 1,234.5
            m = m.replace(".", "").replace(",", ".") if m.rfind(",") > m.rfind(".") else m.replace(",", "")
        elif "," in m:
            m = m.replace(",", ".") if len(m.split(",")[-1]) != 3 else m.replace(",", "")
        try:
            out.append(float(m))
        except ValueError:
            pass
    return out


def answer_uses_results(answer: str, results: List[dict]) -> bool:
    """Sayısal sonuç varsa cevapta en az biri (yuvarlanmış hâli dahil) geçmeli."""
    wanted = [v for r in results for v in T.result_numbers(r)]
    if not wanted:
        return True
    found = _numbers_in(answer)
    return any(abs(f - w) <= max(0.011, abs(w) * 0.005) for w in wanted for f in found)


def run_tool_call(spec, chat) -> List[dict]:
    obj = extract_json(chat(prompt_tool_call(spec), json_mode=True))
    user = str(obj.get("user", "")).strip()
    if not user or not lang_ok(user, spec["lang"]):
        raise ValueError("kullanıcı mesajı yok veya yanlış dil")
    raw_calls = obj.get("calls") or []
    base = {"task": "tool_call", "lang": spec["lang"], "system": tool_system(spec), "tools": T.tool_specs(spec["tools"]),
            "kind": spec["kind"]}
    if spec["kind"] in ("none", "missing", "clarify"):
        answer = str(obj.get("assistant", "")).strip()
        if raw_calls or not answer or not lang_ok(answer, spec["lang"]):
            raise ValueError("araçsız cevap bozuk")
        return [{**base, "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]}]
    try:
        calls = [T.validate_call(c, spec["tools"]) for c in raw_calls]
    except T.ToolError as error:
        raise ValueError(str(error))
    if sorted(c["name"] for c in calls) != sorted(spec["focus"]):
        raise ValueError("istenen araçlar çağrılmadı")
    results = [T.execute(c, spec["state"]) for c in calls]
    answer = str(extract_json(chat(prompt_tool_answer(spec, user, calls, results), json_mode=True)).get("assistant", "")).strip()
    if not answer or not lang_ok(answer, spec["lang"]) or not answer_uses_results(answer, results):
        raise ValueError("son cevap sonuçları kullanmıyor")
    messages = [{"role": "user", "content": user}, {"role": "assistant", "content": "", "tool_calls": calls}]
    messages += [{"role": "tool", "name": c["name"], "content": json.dumps(r, ensure_ascii=False)} for c, r in zip(calls, results)]
    messages.append({"role": "assistant", "content": answer})
    return [{**base, "messages": messages}]


# ---- Eğitimde görülmemiş araçlar (K43): üretici araç tanımlarını da icat eder ----
# LangChain'de araçları kullanıcı tanımlar (ör. robot motoru); model adları ezberlememeli, verilen
# tanımı okuyup çağırmalı. Araç sonuçları burada ortamın parçasıdır (bağlamda verilir); modelin
# öğrendiği şey sonucu okuyup kullanmak, sonuç uydurmak değil.

SYNTH_DOMAINS = [
    ("robot kolu: eklem servoları, tutucu (gripper)", 3), ("tekerlekli robot: sol/sağ motor, hız, yön", 3),
    ("insansı robot: baş, kol ve bacak servoları, denge sensörü (IMU)", 3), ("robot sensörleri: mesafe, sıcaklık, ışık, kamera ile nesne algılama", 3),
    ("robot LED'leri, hoparlör ve ekran yüzü", 2), ("Raspberry Pi GPIO pinleri ve röle", 2), ("akıllı ev: ışık, termostat, priz, perde", 2),
    ("okul: ders programı, not hesaplama, ödev listesi", 1), ("takvim ve hatırlatıcılar", 1), ("küçük bir dükkânın stok kaydı", 1),
    ("kütüphane kitap arama ve ödünç alma", 1), ("hava istasyonu ölçümleri (yerel sensör)", 1), ("müzik çalar", 1),
    ("dosya ve not defteri (yerel)", 1), ("bitki sulama sistemi", 1), ("drone: kalkış, iniş, irtifa, yön", 1),
]
SYNTH_SCENARIOS = [("single", 0.4), ("sequential", 0.25), ("parallel", 0.12), ("clarify", 0.11), ("none", 0.12)]


def specs_tool_call_synth(n: int, seed: int) -> List[dict]:
    rng = random.Random(seed)
    domains = [d for d, w in SYNTH_DOMAINS for _ in range(w)]
    return [{"task": "tool_call_synth", "lang": rng.choice(["tr", "tr", "tr", "en", "en"]), "domain": rng.choice(domains),
             "kind": _pick(rng, SYNTH_SCENARIOS), "n_tools": rng.randint(2, 5), "style": rng.choice(USER_STYLES), "i": i}
            for i in range(n)]


def prompt_tool_call_synth(spec) -> List[dict]:
    lang = LANG_NAME[spec["lang"]]
    ask = {
        "single": "The user's request needs exactly one tool call.",
        "sequential": "The user's request needs two calls in order: the second call's arguments must use a value returned by the first call.",
        "parallel": "The user's request needs two independent calls.",
        "clarify": "The user's request needs a tool but leaves out a required argument; steps is empty and Mergen asks one short question for exactly that value.",
        "none": "The user's message needs no tool (small talk or a general question); steps is empty and Mergen answers directly.",
    }[spec["kind"]]
    return [{"role": "user", "content": (
        "You write training data for Mergen, a small offline assistant that controls devices and robots through tools "
        "defined by the developer at runtime.\n"
        f"Domain: {spec['domain']}. Invent {spec['n_tools']} realistic tools for it in OpenAI function format: "
        '{"name": snake_case English, "description": short English, "parameters": {"type": "object", "properties": '
        '{arg: {"type": string|number|integer|boolean|array, "description": ..., optional "enum": [...]}}, "required": [...]}}. '
        "Use physical units in argument names or descriptions where relevant (degrees, cm, percent, ms).\n"
        f"Then write one realistic user message in {lang} (style: {spec['style']}). {ask} "
        "For each call give a plausible tool result as a JSON object (a device would return this; errors are allowed rarely). "
        f"Finally write Mergen's reply in {lang}, 1-3 sentences, using only the results.\n"
        'Return only JSON: {"tools": [...], "user": "...", "steps": [{"call": {"name": "...", "arguments": {...}}, '
        '"result": {...}}], "assistant": "..."}')}]


def depends_on(args: dict, result: dict, first_args: dict, user: str) -> bool:
    """İkinci çağrı ilk sonuçtan bir değeri aynen ya da kullanıcının verdiği bir sayıyla işlenmiş
    hâliyle kullanıyor mu? (ör. açı 42 okundu, "3 derece ilerlet" → 45)"""
    got = set(T.scalar_values(result)) - set(T.scalar_values(first_args))
    if got & set(T.scalar_values(args)):
        return True
    rs = [float(v) for v in got if re.fullmatch(r"-?\d+(?:\.\d+)?", v)]
    xs = [float(v) for v in T.scalar_values(args) if re.fullmatch(r"-?\d+(?:\.\d+)?", v)]
    us = _numbers_in(user)
    close = lambda a, b: abs(a - b) <= max(0.011, abs(b) * 0.005)
    return any(close(x, y) for x in xs for r in rs for u in us for y in (r + u, r - u, r * u) + ((r / u,) if u else ()))


def parse_tool_call_synth(spec, out: str) -> List[dict]:
    obj = extract_json(out)
    try:
        tools = [T.check_tool_def(t) for t in obj.get("tools") or []]
        by_name = {t["name"]: t for t in tools}
        if len(by_name) != len(tools) or not 2 <= len(tools) <= 6:
            raise ValueError("araç sayısı")
        steps = obj.get("steps") or []
        calls = [T.check_call(s.get("call"), by_name) for s in steps]
    except (T.ToolError, AttributeError, TypeError) as error:
        raise ValueError(str(error))
    results = [s.get("result") for s in steps]
    if any(not isinstance(r, dict) or not r for r in results):
        raise ValueError("sonuç bozuk")
    user, answer = str(obj.get("user", "")).strip(), str(obj.get("assistant", "")).strip()
    if not user or not answer or not lang_ok(user, spec["lang"]) or not lang_ok(answer, spec["lang"]):
        raise ValueError("mesaj yok veya yanlış dil")
    want = {"single": 1, "sequential": 2, "parallel": 2, "clarify": 0, "none": 0}[spec["kind"]]
    if len(calls) != want:
        raise ValueError("çağrı sayısı senaryoya uymuyor")
    if spec["kind"] == "sequential" and not depends_on(calls[1]["arguments"], results[0], calls[0]["arguments"], user):
        raise ValueError("ikinci çağrı ilk sonucu kullanmıyor")
    if calls and not answer_uses_results(answer, [results[-1]]):
        raise ValueError("son cevap sonucu kullanmıyor")
    messages = [{"role": "user", "content": user}]
    if spec["kind"] == "parallel":
        messages.append({"role": "assistant", "content": "", "tool_calls": calls})
        messages += [{"role": "tool", "name": c["name"], "content": json.dumps(r, ensure_ascii=False)} for c, r in zip(calls, results)]
    else:
        for c, r in zip(calls, results):
            messages += [{"role": "assistant", "content": "", "tool_calls": [c]},
                         {"role": "tool", "name": c["name"], "content": json.dumps(r, ensure_ascii=False)}]
    messages.append({"role": "assistant", "content": answer})
    return [{"task": "tool_call_synth", "lang": spec["lang"], "system": TOOL_SYSTEM[spec["lang"]], "tools": tools,
             "kind": spec["kind"], "domain": spec["domain"], "messages": messages}]


# ---- Türkçe pasajlı soru-cevap (K41 biçimi, Türkçe etiketler) ----

PASSAGES_TR = Path(__file__).resolve().parents[3] / "data/raw/rc/wiki_tr_passages.jsonl"


def load_passages(path: Path = PASSAGES_TR) -> List[dict]:
    if not path.exists():
        raise SystemExit(f"{path} yok. Önce: python scripts/gen_data.py --fetch-passages 3000")
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def specs_tr_rc(n: int, seed: int, passages: Optional[List[dict]] = None) -> List[dict]:
    passages = passages if passages is not None else load_passages()
    rng = random.Random(seed)
    order = list(range(len(passages)))
    rng.shuffle(order)
    specs = []
    for i in range(min(n, len(order))):
        gold = passages[order[i]]
        pool = [j for j in range(len(passages)) if passages[j]["title"] != gold["title"]]
        k = rng.randint(2, 4)
        specs.append({"task": "tr_rc", "lang": "tr", "gold": gold, "distractors": [passages[j] for j in rng.sample(pool, k)],
                      "no_oracle": rng.random() < NO_ORACLE_RATE, "pos": rng.randint(0, k), "n_q": rng.choice([2, 3]), "i": i})
    return specs


def prompt_tr_rc(spec) -> List[dict]:
    g = spec["gold"]
    return [{"role": "user", "content": (
        f"Aşağıdaki Türkçe Vikipedi pasajını oku.\n\nBaşlık: {g['title']}\n{g['text']}\n\n"
        f"Bu pasaja dayanan {spec['n_q']} farklı soru yaz; cevabı yalnız bu pasajda olsun. Her soru için:\n"
        "- \"question\": doğal bir Türkçe soru (pasajı görmemiş birinin soracağı gibi),\n"
        "- \"answer\": Mergen adlı yardımsever asistanın 1-2 cümlelik, açıklayıcı ve doğal Türkçe cevabı; yalnız pasajdaki bilgiyi kullan,\n"
        "- \"short_answer\": cevabın özü olan kısa ifade (pasajda aynen geçen birkaç kelime),\n"
        "- \"evidence\": cevabı destekleyen, pasajdan harfi harfine kopyalanmış bir cümle veya cümle parçası.\n"
        'Yalnız JSON döndür: {"qa": [{"question": "...", "answer": "...", "short_answer": "...", "evidence": "..."}]}')}]


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def parse_tr_rc(spec, out: str) -> List[dict]:
    gold, passage = spec["gold"], _norm(spec["gold"]["text"])
    qas = []
    for item in extract_json(out).get("qa", []):
        q, a = str(item.get("question", "")).strip(), str(item.get("answer", "")).strip()
        short, ev = str(item.get("short_answer", "")).strip(), str(item.get("evidence", "")).strip()
        if q and a and short and len(ev) >= 15 and _norm(ev) in passage and _norm(short) in passage and lang_ok(a, "tr") \
                and identity_ok({"q": q, "a": a, "_context": gold["text"] + " " + gold["title"]}):
            qas.append((q, a, short))
    if not qas:
        raise ValueError("pasaja dayanan soru yok")
    distractors = [(d["title"], d["text"]) for d in spec["distractors"]]
    if spec["no_oracle"] and not any(_mentions(d[1], [s for _, _, s in qas]) for d in distractors):
        text = render(distractors, [(q, NO_ANSWER_TR) for q, _, _ in qas], lang="tr")
    else:
        docs = distractors[:spec["pos"]] + [(gold["title"], gold["text"])] + distractors[spec["pos"]:]
        cite = _cite([spec["pos"] + 1], "tr")
        text = render(docs, [(q, f"{a} {cite}") for q, a, _ in qas], lang="tr")
    context = " ".join(f"{t} {x}" for t, x in [(gold["title"], gold["text"])] + distractors)
    return [{"task": "tr_rc", "lang": "tr", "text": text, "source": f"wikipedia-tr:{gold['title']}", "_context": context}]


TASKS: Dict[str, dict] = {
    "textbook": {"specs": specs_textbook, "prompt": prompt_textbook, "parse": parse_textbook, "out_tokens": 800},
    "cs_qa": {"specs": specs_cs_qa, "prompt": prompt_cs_qa, "parse": parse_qa_list, "out_tokens": 900},
    "code": {"specs": specs_code, "prompt": prompt_code, "parse": parse_code, "out_tokens": 600},
    "smalltalk": {"specs": specs_smalltalk, "prompt": prompt_smalltalk, "parse": parse_smalltalk, "out_tokens": 300},
    "persona": {"specs": specs_persona, "prompt": prompt_persona, "parse": parse_persona, "out_tokens": 450},
    "unknown": {"specs": specs_unknown, "prompt": prompt_unknown, "parse": parse_qa_list, "out_tokens": 400},
    "tool_call": {"specs": specs_tool_call, "prompt": prompt_tool_call, "run": run_tool_call, "out_tokens": 250, "calls": 2},
    "tool_call_synth": {"specs": specs_tool_call_synth, "prompt": prompt_tool_call_synth, "parse": parse_tool_call_synth,
                        "out_tokens": 700, "json": True},
    "tr_rc": {"specs": specs_tr_rc, "prompt": prompt_tr_rc, "parse": parse_tr_rc, "out_tokens": 500, "json": True,
              "in_tokens": 700},
}


def spec_id(spec: dict) -> str:
    return f"{spec['task']}:{spec['i']}"
