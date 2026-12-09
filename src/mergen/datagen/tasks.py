"""Veri üretim görevleri: tohumlar, istemler, ayrıştırma ve doğrulama.

Her görev deterministik bir "spec" listesi üretir (aynı spec iki kez üretilmez),
spec'ten bir istem kurar ve model çıktısını standart kayıtlara çevirir.
Standart kayıt: {"task", "lang", "system", "history": [[u, a]], "user", "assistant"}
veya ön eğitim için {"task", "lang", "text"}.
"""

import json
import random
import re
from typing import Callable, Dict, List, Optional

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


TASKS: Dict[str, dict] = {
    "textbook": {"specs": specs_textbook, "prompt": prompt_textbook, "parse": parse_textbook, "out_tokens": 800},
    "cs_qa": {"specs": specs_cs_qa, "prompt": prompt_cs_qa, "parse": parse_qa_list, "out_tokens": 900},
    "code": {"specs": specs_code, "prompt": prompt_code, "parse": parse_code, "out_tokens": 600},
    "smalltalk": {"specs": specs_smalltalk, "prompt": prompt_smalltalk, "parse": parse_smalltalk, "out_tokens": 300},
    "persona": {"specs": specs_persona, "prompt": prompt_persona, "parse": parse_persona, "out_tokens": 450},
    "unknown": {"specs": specs_unknown, "prompt": prompt_unknown, "parse": parse_qa_list, "out_tokens": 400},
}


def spec_id(spec: dict) -> str:
    return f"{spec['task']}:{spec['i']}"
