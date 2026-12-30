# RAG darboğazı ve hızlandırma yolları (K38, K47)

Mimari: taban model konuşur ve okuduğunu anlar, alan bilgisi dış bellekte (RAG) durur (K38–K40). Pi 3'te her cevaptan önce getirilen pasajların okunması (prefill) gerekiyor; ölçek hesabında (HAFIZA 2026-12-30) sistemin darboğazı bu çıktı.

## 1. Bir RAG cevabının adımları ve maliyeti

| Adım | Şu anki hat (`scripts/build_rag_index.py`, `rag_search.py`) | Maliyet |
|---|---|---|
| Sorgu gömme | multilingual-e5-small (118M parametre; ~96M'i sözlük gömmesi) | Ayrı bir model: fp32 ~470 MB, int8 ~120 MB bellek. Sorgu kısa (~20 token), hesap küçük |
| Arama | sqlite-vec, 384 boyut, düz tarama | 100k parça × 384 ≈ 38M çarpma; ms düzeyi (tahmin) |
| **Pasajları okuma (prefill)** | top-3 × 500 karakter, yaklaşık 1.000 token istem | **Asıl darboğaz** (aşağıda) |
| Cevap üretimi | token token | Bellek bant genişliğine bağlı |

### Ölçüm: 1.024 token okuma süresi (2026-12-30)
Ryzen 5 5600G, 4 iş parçacığı (Pi 3 çekirdek sayısı), PyTorch fp32, rastgele ağırlık, a6 spike ayarı, seyreklik kullanılmıyor.

| Aday | 128 token | 512 token | 1.024 token |
|---|---|---|---|
| A 34M | 0,06 sn | 0,19 sn | 0,41 sn |
| B 53M | 0,09 sn | 0,31 sn | 0,72 sn |
| C 110M | 0,17 sn | 0,61 sn | 1,29 sn |

Pi 3 tahmini (ölçülmedi, kart yok): Cortex-A53 1,2 GHz, 128 bit NEON. Çekirdek başına tepe fp32 hızı Zen 3'ün ~1/15'i; gerçek iş yükünde fark genelde daha büyük. Çarpan 15–40 alınırsa 1.024 token: **A ~6–16 sn, B ~11–29 sn, C ~19–52 sn** (tahmin). Ölçülen bellek bant genişliği ~2,1–2,2 GB/s (RAMspeed, OpenBenchmarking); bu, int8 ağırlıkla üretim hızına üst sınır koyar: A ~60, B ~38, C ~18 tok/s (tavan, tahmin).

Sonuç: robotun her cevaptan önce 10–50 sn beklemesi kabul edilemez. Hedef: cevaba başlama süresi (TTFT) Pi 3'te ~2 sn.

## 2. Yöntemler (ucuzdan pahalıya)

| # | Yöntem | Ne kazandırır | Bedeli | Eğitim gerekir mi |
|---|---|---|---|---|
| 1 | **Kısa parça**: pasaj yerine cümle/paragraf düzeyi getirme (~60–150 token), top-k ve yeniden sıralama ile yalnız gerekeni bağlama koymak | Okuma süresi token sayısıyla doğru orantılı: 1.000 → 150 token ≈ 6–7× | İnce parça bağlamı kaçırabilir; cevap kalitesi ölçülmeli | Hayır (RAFT verisi parça boyuna uyarlanmalı) |
| 2 | **Sözcük tabanlı arama** (SQLite FTS5 / BM25) veya karma | e5-small'ı (118M) Pi'den kaldırır, ~120–470 MB bellek kazancı | Türkçe ekler için kök/harf n-gramı gerekir; anlamsal eşleşme zayıf | Hayır |
| 3 | **Önceden hesaplanmış pasaj KV'si** (TurboRAG, Block-Attention): her pasaj çevrimdışı ayrı okunur, KV'si diske yazılır; cevapta yalnız soru okunur | Yayınlarda TTFT ~9× (TurboRAG) ile ~%98,7 düşüş (Block-Attention, 32K bağlam); bizde okuma ≈ yalnız soru | Depolama: token başına 2·L·d bayt (int8). 300 token'lık pasaj A ~2,4 MB, C ~7,7 MB; 10k pasaj A ~24 GB, C ~77 GB. SD kartta alan DB'si küçük tutulmalı veya 4 bit | **Evet**: model pasajları birbirinden bağımsız okumayı görmeli (blok dikkat maskesi). SFT/RAFT aşamasında, taban eğitimini engellemez |
| 4 | **Pasaj sıkıştırma** (xRAG: pasaj başına 1 token; REFRAG: parça gömmeleri, TTFT 30,85×) | Okunacak token sayısı 16–32× veya daha çok azalır | Yayınlar 7B+ modellerde; 50–100M modelde işe yarayıp yaramadığı bilinmiyor (araştırma riski yüksek) | Evet (köprü/projeksiyon katmanı) |
| 5 | **Seyrek spike çıkarım motoru** (K27): yalnız aktif girişlerin ağırlık satırlarını topla | Mikro ölçüm (HAFIZA 6.4): 107M FFN şeklinde %20 aktiflikte 3,2×, %5'te 8× | Rust/NEON motoru yazılmalı | Hayır |
| 6 | **SNN'e özgü bellek** (K38b): modelin kendi spike desenini anahtar olarak kullanan getirme (Hamming uzaklığı) | Ayrı gömme modeli gerekmez; ikili karşılaştırma Pi'de çok ucuz | Araştırma; geri getirme kalitesi bilinmiyor | Evet |
| 7 | **Bekleme gizleme**: cevap akışı + robotun kısa dolgu cümlesi ("bir bakayım"), sık sorulan soruların önbelleği | Algılanan bekleme düşer | Gerçek hız değil | Hayır |

Etkiler çarpılır: kısa parça (1) × seyrek motor (5) × önceden hesaplanmış KV (3) birlikte C boyunda bile ~2 sn hedefini mümkün kılar (tahmin, ölçülecek).

## 3. Çalışma planı

1. **Döküm ölçümü (şimdi, PC'de 4 iş parçacığı):** sorgu gömme, arama, okuma, üretim sürelerini tek komutla ölçmek; parça boyu (60/150/300/500 token) ve top-k'ye göre okuma süresi. Pi gelince aynı ölçüm kartta.
2. **Eğitimsiz kazançlar:** kısa parça + FTS5/BM25 karma arama; doğruluk `data/eval/` setiyle (pasajlı/pasajsız soru-cevap farkı) ölçülür.
3. **Blok dikkat kararı (SFT'den önce):** önceden hesaplanmış KV kullanılacaksa RAFT/SFT verisinde pasajlar bağımsız bloklar halinde, maske ile eğitilir. Taban eğitimini ve ölçek denemesini etkilemez.
4. **Seyrek motor (K27)** taban model seçildikten sonra.
5. **Araştırma kolu:** xRAG/REFRAG tarzı sıkıştırma ve spike desenli bellek; makale katkısı adayı.

## Kaynaklar
- TurboRAG (EMNLP 2025): https://arxiv.org/abs/2410.07590
- Block-Attention for Efficient RAG: https://arxiv.org/abs/2409.15355
- xRAG (NeurIPS 2024): https://arxiv.org/abs/2405.13792
- REFRAG (Meta, 2025): https://arxiv.org/abs/2509.01092
- EdgeRAG (uç cihazda dizin belleği): https://arxiv.org/abs/2412.21023
- Pi 3 bellek bant genişliği (RAMspeed): https://openbenchmarking.org/result/1604209-GA-RPI3RAMSP14
