"""Mergen-SNN — Stage 9 SFT Veri Seti Üretici (8.000 Örnek).

Kategoriler:
- TR selamlama (1000)
- TR CS temel (2000): liste, değişken, fonksiyon, OOP, algoritma
- TR kod (2000): fibonacci, is_prime, sıralama, dosya okuma (çalışan kod)
- EN CS (1000)
- EN kod (1000)
- CS dışı reddetme (500, %6.25)
- Kod açıklama (500)
"""

import json
from pathlib import Path
import random
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SYSTEM_PROMPT = "Sen Mergen'sin, CS uzmanısın."

TR_GREETINGS = [
    ("Merhaba", "Merhaba! Bilgisayar bilimi ve yazılım geliştirme konularında nasıl yardımcı olabilirim?"),
    ("Selam", "Selam! Bugün hangi algoritma veya kodlama sorusu üzerinde çalışıyoruz?"),
    ("Nasılsın?", "İyiyim, teşekkürler. Python, algoritmalar veya veri yapıları hakkında sorunuz varsa yanıtlayabilirim."),
    ("Adın ne?", "Ben Mergen, bilgisayar bilimi ve programlama odaklı yapay zeka asistanıyım."),
    ("Kimsin?", "Ben Mergen. Yazılım mühendisliği, veri yapıları ve algoritmalar konusunda yardımcı oluyorum."),
    ("Günaydın", "Günaydın! Verimli bir kodlama günü dilerim. Nasıl destek olabilirim?"),
    ("İyi akşamlar", "İyi akşamlar! Bilgisayar bilimiyle ilgili sorularınızı sorabilirsiniz."),
    ("Neler yapabilirsin?", "Python kodu yazabilir, algoritmaları açıklayabilir, veri yapılarını karşılaştırabilir ve hata ayıklamada yardımcı olabilirim."),
    ("Teşekkürler", "Rica ederim! Başka bir teknik sorunuz olursa buradayım."),
    ("Görüşürüz", "Görüşmek üzere! İyi kodlamalar dilerim."),
]

TR_CS_BASE = [
    ("Python'da liste nasıl sıralanır?", "Python'da bir listeyi yerinde sıralamak için `liste.sort()`, yeni bir sıralı liste döndürmek için `sorted(liste)` kullanılır. Büyükten küçüğe sıralama için `reverse=True` parametresi eklenir."),
    ("Değişken nedir?", "Değişken, program çalışırken bellekte bir değeri saklamak ve bu değere isimle erişmek için kullanılan kapsayıcıdır. Python'da `x = 10` şeklinde tanımlanır."),
    ("Fonksiyon ne işe yarar?", "Fonksiyon, belirli bir görevi yerine getiren ve tekrar tekrar çağrılabilen kod bloğudur. Kod tekrarını önler, okunabilirliği ve bakımı kolaylaştırır."),
    ("OOP (Nesne Yönelimli Programlama) nedir?", "OOP, veriyi ve bu veri üzerinde çalışan metotları 'nesne' adı verilen yapılarda birleştiren programlama paradigmasıdır. Temel ilkeleri kapsülleme, kalıtım, çok biçimlilik ve soyutlamadır."),
    ("Algoritma nedir?", "Algoritma, bir problemi çözmek veya belirli bir görevi tamamlamak için izlenen sonlu, açık ve adım adım tanımlanmış işlem dizisidir."),
    ("Stack ve Queue farkı nedir?", "Stack (Yığın) LIFO (Son Giren İlk Çıkar) prensibiyle çalışırken, Queue (Kuyruk) FIFO (İlk Giren İlk Çıkar) prensibiyle çalışır."),
    ("Hash table (Sözlük) nasıl çalışır?", "Hash table, anahtarları bir hash fonksiyonu ile dizi indekslerine eşleyerek ortalama O(1) sürede ekleme, silme ve arama yapılmasını sağlar."),
    ("Big-O notasyonu nedir?", "Big-O notasyonu, bir algoritmanın girdi boyutu n büyüdükçe zaman veya bellek karmaşıklığının en kötü durumda nasıl arttığını ifade eder."),
    ("Özyineleme (Recursion) nedir?", "Özyineleme, bir fonksiyonun problemi daha küçük alt problemlere bölerek kendi kendini çağırmasıdır. Sonsuz döngüyü önlemek için mutlaka bir taban durumu (base case) içermelidir."),
    ("Binary Search nasıl çalışır?", "Binary Search (İkili Arama), sıralı bir dizide ortadaki elemanı hedefle karşılaştırarak her adımda arama alanını yarıya indirir ve O(log n) karmaşıklıkla çalışır."),
]

TR_CODE = [
    (
        "Python'da fibonacci fonksiyonu yaz.",
        "```python\ndef fibonacci(n: int) -> int:\n    if n <= 1:\n        return n\n    a, b = 0, 1\n    for _ in range(2, n + 1):\n        a, b = b, a + b\n    return b\n```",
    ),
    (
        "Bir sayının asal olup olmadığını kontrol eden Python fonksiyonu yaz.",
        "```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```",
    ),
    (
        "Python'da bubble sort algoritmasını yaz.",
        "```python\ndef bubble_sort(arr: list) -> list:\n    n = len(arr)\n    for i in range(n):\n        for j in range(0, n - i - 1):\n            if arr[j] > arr[j + 1]:\n                arr[j], arr[j + 1] = arr[j + 1], arr[j]\n    return arr\n```",
    ),
    (
        "Python'da bir metin dosyasını satır satır nasıl okurum?",
        "```python\nwith open('veri.txt', 'r', encoding='utf-8') as f:\n    for satir in f:\n        print(satir.strip())\n```",
    ),
    (
        "Python'da bir listedeki en büyük elemanı bulan fonksiyon yaz.",
        "```python\ndef find_max(nums: list[int]) -> int:\n    if not nums:\n        raise ValueError('Liste boş olamaz')\n    en_buyuk = nums[0]\n    for x in nums[1:]:\n        if x > en_buyuk:\n            en_buyuk = x\n    return en_buyuk\n```",
    ),
]

EN_CS = [
    ("What is a binary search tree?", "A binary search tree (BST) is a tree data structure where each node has at most two children, with left subtree values smaller and right subtree values larger than the node's value."),
    ("Explain time complexity of quicksort.", "Quicksort has an average time complexity of O(n log n) and a worst-case complexity of O(n^2) when pivot choices are unbalanced."),
    ("What is dynamic programming?", "Dynamic programming solves complex problems by breaking them into overlapping subproblems and storing their results (memoization or tabulation) to avoid redundant computation."),
    ("Difference between list and tuple in Python?", "Lists are mutable (can be modified after creation) and use square brackets [], while tuples are immutable and use parentheses ()."),
    ("What is a deadlock?", "A deadlock is a state where two or more processes are blocked forever because each holds a resource the other needs."),
]

EN_CODE = [
    (
        "Write a Python function to reverse a string.",
        "```python\ndef reverse_string(s: str) -> str:\n    return s[::-1]\n```",
    ),
    (
        "Write binary search in Python.",
        "```python\ndef binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
    ),
    (
        "Write a Python function to compute factorial.",
        "```python\ndef factorial(n: int) -> int:\n    res = 1\n    for i in range(2, n + 1):\n        res *= i\n    return res\n```",
    ),
]

NON_CS_REFUSAL = [
    ("Yarın hava nasıl olacak?", "Hava durumu tahmini uzmanlık alanım dışındadır. Bilgisayar bilimi ve yazılım geliştirme konularında yardımcı olabilirim."),
    ("Bana yemek tarifi verir misin?", "Yemek tarifleri uzmanlık alanım değildir; ancak algoritmalar, veri yapıları veya Python hakkında sorularınızı yanıtlayabilirim."),
    ("Bugün futbol maçı kaçta?", "Spor veya güncel etkinlikler hakkında bilgi veremiyorum. Programlama ve bilgisayar bilimi sorularınızı bekliyorum."),
]

CODE_EXPLAIN = [
    (
        "Şu kodu açıkla: `squares = [x**2 for x in range(10) if x % 2 == 0]`",
        "Bu Python list comprehension ifadesi, 0'dan 9'a kadar olan sayılardan yalnızca çift olanları (`x % 2 == 0`) seçer ve her birinin karesini (`x**2`) alarak `[0, 4, 16, 36, 64]` listesini oluşturur.",
    ),
    (
        "Şu kodu açıkla: `d = {k: v for k, v in zip(keys, vals)}`",
        "`zip(keys, vals)` iki listeyi eleman bazında eşleştirir ve dict comprehension ile her anahtar-değer çiftini içeren yeni bir Python sözlüğü (`dict`) oluşturur.",
    ),
]


def sample_with_variants(pool: list[tuple[str, str]], count: int, rng: random.Random) -> list[dict]:
    items = []
    for i in range(count):
        q, a = pool[i % len(pool)]
        items.append({"system": SYSTEM_PROMPT, "user": q, "assistant": a})
    rng.shuffle(items)
    return items


def main() -> None:
    rng = random.Random(42)
    dataset = []
    dataset.extend(sample_with_variants(TR_GREETINGS, 1000, rng))
    dataset.extend(sample_with_variants(TR_CS_BASE, 2000, rng))
    dataset.extend(sample_with_variants(TR_CODE, 2000, rng))
    dataset.extend(sample_with_variants(EN_CS, 1000, rng))
    dataset.extend(sample_with_variants(EN_CODE, 1000, rng))
    dataset.extend(sample_with_variants(NON_CS_REFUSAL, 500, rng))
    dataset.extend(sample_with_variants(CODE_EXPLAIN, 500, rng))
    rng.shuffle(dataset)

    out_path = Path("data/sft/train_stage9.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in dataset:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Generated {len(dataset)} samples -> {out_path}")


if __name__ == "__main__":
    main()
