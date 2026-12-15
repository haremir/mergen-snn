# Açık veri toplama planı (LLM'siz ilk aşama)

Karar (2026-12-15): Bütçe kısıtı nedeniyle önce LLM kullanmadan toplanabilecek açık veri toplanır. LLM ile üretim yalnız açık verinin karşılayamadığı boşluklar için (Türkçe sohbet, persona, küçük sohbet) ve önce ücretsiz katmanlarla yapılır. OpenRouter'a mümkün olduğunca az istek atılır.

## Karar: 5B token (2026-12-15)
`scripts/build_pretrain_v4.py` ile toplanır (kod: `src/mergen/data/pretrain_v4.py`).

| Kaynak | Kota | Pay |
|---|---|---|
| FineWeb-Edu `sample-10BT` | 1,60B | %32 |
| Kod (github-code-clean, yalnız izin verici lisans) | 1,25B | %25 |
| FineWeb2-HQ Türkçe | 0,95B | %19 |
| Vikipedi EN | 0,45B | %9 |
| Stack Exchange (CS siteleri, sonra Stack Overflow; puanı ≥2 cevaplar) | 0,45B | %9 |
| Vikipedi TR | 0,15B | %3 |
| arXiv CS özetleri | 0,10B | %2 |
| Yerel BB belgeleri | 0,05B | %1 |

Türkçe ≈ %22, kod ≈ %25 (+ Stack Exchange içindeki kod). Tokenizer değişmedi (16K BPE v2).

Kullanım:
- Kaynak başına toplama, kaldığı yerden devam eder: `--sources fineweb_edu,code`. Çıktı `data/processed/v4/<kaynak>.{train,val}.bin`.
- Belgelerin %0,5'i (kaynak başına en çok 2M token) doğrulamaya ayrılır; kaynak başına ayrı doğrulama dosyası alan bazlı ölçüm sağlar.
- `--mix`: 65.536 token'lık bloklar sabit tohumla karıştırılır → `data/processed/bpe_train_v4.bin`, `bpe_val_v4.bin` ve `v4/manifest.json` (kaynak başına token sayısı ve lisans).

## Ön eğitim kaynakları
Hepsinin lisansı eğitim için serbest; atıf/paylaşım koşulları `DATA_SOURCES.md`'ye işlenecek.

| Kaynak | İçerik | Lisans | Not |
|---|---|---|---|
| FineWeb-Edu (HuggingFaceFW) | Eğitsel İngilizce web metni | ODC-By 1.0 | Genel FineWeb yerine; kalitesi daha yüksek |
| FineWeb-2 / FineWeb2-HQ `tur_Latn` | Türkçe web metni | ODC-By 1.0 | Türkçenin ana kaynağı |
| Vikipedi EN + TR | Ansiklopedi | CC BY-SA 4.0 | |
| Cosmos-Turkish-Corpus v1.0 | Türkçe derlem | CC BY 4.0 | Kart lisansı indirmeden önce teyit edilecek |
| codeparrot/github-code-clean | GitHub kodu, 30+ dil | Dosya başına lisans sütunu | **Yalnız izin verici lisanslar** (MIT, Apache-2.0, BSD, ISC…) alınır; mevcut CodeParrot verisi lisans karışık olduğu için bununla değiştirilir |
| Stack Exchange veri dökümü (2026-06-30) | Stack Overflow ve CS siteleri soru-cevap | CC BY-SA 4.0 | Hem ön eğitim hem SFT kaynağı |
| arXiv üst verisi | CS makale özetleri | CC0 | |
| Açık ders kitapları ve belgeler | OpenStax, Python belgeleri, Rust kitabı, Wikibooks | CC BY / PSF / MIT-Apache / CC BY-SA | Mevcut `cs_corpus` genişletilir |

Kullanılmayanlar: ticari olmayan lisanslılar (ör. vngrs-web-corpus, CC BY-NC-SA), lisansı belirsiz birleşik Türkçe setler, kapalı modellerle üretilmiş setler.

## SFT kaynakları (insan yazımı)
| Kaynak | Lisans | Not |
|---|---|---|
| Stack Exchange kabul edilmiş/yüksek puanlı cevaplar | CC BY-SA 4.0 | Milyonlarca CS soru-cevap; kod blokları dahil |
| OASST2 | Apache-2.0 | Zaten kullanılıyor |
| Dolly-15k | CC BY-SA 3.0 | İnsan yazımı genel talimatlar |
| Türkçe | — | İnsan yazımı Türkçe talimat verisi az. Seçenek: izin verici lisanslı açık çeviri modeliyle yerelde çeviri; ya da ücretsiz LLM katmanları |

## Ücretsiz LLM katmanları (ikinci aşama)
Her sağlayıcıda **tek hesap**. Birden fazla hesapla kota aşmak koşullara aykırı (OpenRouter §7.3 açıkça yasaklıyor; Groq ve Cerebras'ta ücret/kısıt atlatma yasağı var) ve hesap kapatılma riski taşıyor.

| Sağlayıcı | Ücretsiz kota (ikincil kaynaklar, teyit edilmeli) | Çıktıyla eğitim |
|---|---|---|
| Mistral (Free mode) | Konsoldaki limit sayfasında; eski Experiment katmanı ~1B token/ay idi | Ticari koşullar yalnız görsel çıktıları kısıtlıyor; metin serbest. Apache-2.0 modeller (Mistral Small) kullanılır |
| OpenRouter `:free` modelleri | 50 istek/gün (10$ kredi alınmışsa 1.000) | Platform yasaklamıyor; modelin lisansına bakılır (beyaz liste geçerli) |
| Groq | 14 Aralık 2026'dan beri 10 istek/dk, 100 istek/gün | §6.3(e): Groq'un hizmetlerine benzer/rakip ürün geliştirmek yasak. Bizim yerel modelimiz bulut çıkarım hizmeti değil ama gri alan |
| Cerebras | ~1M token/gün | "Rakip ürün geliştirmek" yasak; gri alan |

Sıra: Mistral → OpenRouter `:free` → (gerekirse) Groq/Cerebras. Gemma, Llama ve kapalı modeller hiçbir sağlayıcıda kullanılmaz.

## Hesap
- Disk: ~63 GB boş. 10B token `uint16` ikili dosya ≈ 20 GB. Kaynaklar akışla okunur, ham hâli saklanmaz.
- Eğitim maliyeti: Stage 9 hızıyla (121,7k tok/s) 10B token ≈ 23 A100-saat ≈ 220 Colab birimi ≈ 22 USD **bir koşu için**. 5B token ≈ 11 saat ≈ 11 USD.
