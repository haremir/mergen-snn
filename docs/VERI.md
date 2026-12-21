# Veri: kaynaklar, lisanslar ve üretim

Veri sürümlerinin geçmişi ve kararların gerekçeleri [HAFIZA.md](../HAFIZA.md) bölüm 5 ve 7'de. Bu belge güncel kaynakları, lisansları ve kullanım komutlarını tutar.

## İlkeler
- Önce LLM'siz açık veri (2026-12-15 kararı, bütçe). LLM ile üretim yalnız açık verinin karşılayamadığı boşluklar için (Türkçe sohbet, persona, küçük sohbet), önce ücretsiz katmanlarla.
- Kapalı modellerin (Claude, GPT, Gemini) ve Gemma/Llama gibi özel lisanslı modellerin çıktısı alınmaz. Aynı ilkeyle kapalı modellerle üretilmiş setler (Evol-Instruct, Magicoder vb.) de alınmaz. İstisna: Turkish-Alpaca / Turkish-CodeAlpaca, kullanıcı kararıyla riski kabul edilerek SFT'de kullanıldı.
- Lisans etiketi tek başına yetmez; verinin hangi yöntemle ve hangi modelle üretildiğine bakılır.
- Ticari olmayan lisanslılar (ör. CC BY-NC-SA) ve lisansı belirsiz birleşik setler alınmaz.
- Değerlendirme seti (`data/eval/`) hiçbir eğitime ve üretime girmez.

## Ön eğitim verisi v4 (5B token)
Toplama: `scripts/build_pretrain_v4.py` (kod: `src/mergen/data/pretrain_v4.py`). Tokenizer 16K BPE v2.

| Kaynak | Kota | Pay | Lisans |
|---|---|---|---|
| FineWeb-Edu `sample-10BT` | 1,60B | %32 | ODC-By 1.0 |
| Kod (codeparrot/github-code-clean, yalnız MIT/Apache-2.0/BSD/ISC…) | 1,25B | %25 | Dosya başına izin verici lisans |
| FineWeb2-HQ Türkçe (`tur_Latn`) | 0,95B | %19 | ODC-By 1.0 |
| Vikipedi EN | 0,45B | %9 | CC BY-SA 4.0 |
| Stack Exchange (CS siteleri, sonra Stack Overflow; puanı ≥2 cevaplar, döküm 2026-06-30) | 0,45B | %9 | CC BY-SA 4.0 |
| Vikipedi TR | 0,15B | %3 | CC BY-SA 4.0 |
| arXiv CS özetleri | 0,10B | %2 | CC0 |
| Yerel CS belgeleri (açık ders kitapları, dil belgeleri) | 0,05B | %1 | CC BY / PSF / MIT-Apache / CC BY-SA |

Sonuç: 4,99B eğitim + 11,4M doğrulama token'ı (arXiv ve yerel belgeler tükendiği için kotanın biraz altında). Türkçe ≈ %22, kod ≈ %25.

Kullanım:
- Kaynak başına toplama, kaldığı yerden devam eder: `--sources fineweb_edu,code`. Çıktı `data/processed/v4/<kaynak>.{train,val}.bin`.
- Belgelerin %0,5'i (kaynak başına en çok 2M token) doğrulamaya ayrılır → alan bazlı ölçüm (`data/processed/v4_val/{tr,en,code,qa}.bin`).
- `--mix`: 65.536 token'lık bloklar sabit tohumla karıştırılır → `data/processed/bpe_train_v4.bin`, `bpe_val_v4.bin`, `v4/manifest.json` (kaynak başına token ve lisans). İlk 1B token `bpe_train_v4_1b.bin` olarak 17M deneylerinde kullanıldı.

Aday ama alınmamış: Cosmos-Turkish-Corpus v1.0 (CC BY 4.0, kart teyidi bekliyor). Alınmayan: vngrs-web-corpus (CC BY-NC-SA).

Eski v1 derleminin kaynakları (Ekim 2026): Python belgeleri (PSF), GNU C kılavuzu (GNU FDL), cppreference (CC BY-SA 3.0), Cython belgeleri (Apache-2.0), OSTEP, Computer Science from the Bottom Up (GNU FDL), Dive into Systems (CC BY-NC-ND 4.0), Papers We Love GC makaleleri, Unix Time-Sharing System makalesi.

## SFT verisi
Kurulum: `scripts/build_sft_data.py` (ham açık setler + `data/gen/`) → `scripts/prepare_sft_data.py` (ikili + kayıp maskesi) → `scripts/train_sft.py`.

**Kullanılan (2026-12-09):** OASST2 (Apache-2.0, gönüllü insan yazımı, çok turlu; Türkçesi çok az) + Turkish-Alpaca / Turkish-CodeAlpaca. 70.511 eğitim + 1.458 doğrulama.

**Aday:** Stack Exchange kabul edilmiş / yüksek puanlı cevaplar (CC BY-SA 4.0, milyonlarca CS soru-cevap), Dolly-15k (CC BY-SA 3.0) ve Türkçe çevirisi atasoglu/databricks-dolly-15k-tr (Google çevirisi, konular genel).

**Alınmayan Türkçe setler (2026-12-09 taraması):** LLM üretimi veya LLM setinin çevirisi olanlar (serhatkagans/turkish-chat-sft-v3, Uunan/turkish-knowledge-sft, tascib/turkish-instruction…), üretim yöntemi belirsiz olanlar (avometre/turkish-wikipedia-qa), şablonla üretilmiş değersizler (GoktugD/turkish-extractive-qa-1.5m). Türkçe CS/kod talimat verisi için temiz kaynak bulunamadı.

**Hedef bileşim (≥20.000 benzersiz, gerçek sayılar kaynaklara göre yeniden yazılacak):** kod yazma 6.000, CS kavram açıklama 5.000, çok turlu sohbet 4.000, genel sohbet / kimlik 2.000, kapsam dışı / "emin değilim" 2.000, uzun yanıt 1.000+.

**Kurallar:** aynı (soru, yanıt) bir kez, %90'dan fazla benzer sorular elenir; kod örnekleri çalıştırılarak doğrulanır; yanıt uzunluğu çeşitli; sistem istemi birkaç varyant; %5 doğrulama soru bazında ayrılır.

Kullanılmayan: `data/sft/train_stage9.jsonl` (8000 satır, 38 benzersiz).

## LLM ile veri üretimi (OpenRouter)
Kod: `scripts/gen_data.py`, `src/mergen/datagen/`. Lisans beyaz listesi, USD bütçe sınırı, kaldığı yerden devam; kod örnekleri testleriyle çalıştırılır, geçmeyen atılır.

### İzinli modeller (fiyatlar OpenRouter API'sinden 2026-12-09, USD / 1M token)
| Model | Lisans | Giriş | Çıkış | Not |
|---|---|---|---|---|
| deepseek/deepseek-v4.1-flash-1017 | MIT | 0,020 | 0,200 | İlk aday |
| qwen/qwen4-35b-a3b | Apache-2.0 | 0,024 | 0,144 | En ucuz; ilk aday |
| z-ai/glm-5.3-flash | MIT | 0,042 | 0,184 | Aday |
| openai/gpt-oss-20b | Apache-2.0 | 0,030 | 0,130 | Türkçesi pilotta görülecek |
| mistralai/mistral-small-3.2-24b-instruct | Apache-2.0 | 0,075 | 0,200 | |
| deepseek/deepseek-v4-flash | MIT | 0,090 | 0,180 | |
| qwen/qwen3.5-9b | Apache-2.0 | 0,085 | 0,125 | Küçük |
| openai/gpt-oss-120b | Apache-2.0 | 0,090 | 0,360 | |
| deepseek/deepseek-v4.1-flash | MIT | 0,120 | 0,480 | |
| qwen/qwen3-coder-next | Apache-2.0 | 0,120 | 0,800 | Kod için |
| mistralai/mistral-small-2603 | Apache-2.0 | 0,150 | 0,600 | |
| deepseek/deepseek-v3.2 | MIT | 0,280 | 0,420 | Kalite referansı |
| qwen/qwen3-235b-a22b-2507 | Apache-2.0 | 0,090 | 0,550 | Kalite referansı |
| deepseek/deepseek-r1-0528 | MIT (distilasyon açıkça serbest) | 0,500 | 2,150 | Pahalı |

Kullanılmayan: Gemma, Llama, GLM-5.3 (özel lisans), Nemotron, MiniMax, Qwen2.5-72B, kapalı modeller, `~...-latest` takma adları. Güncel liste: `python scripts/gen_data.py --list`.

### Görevler
| Görev | Ne üretir | Doğrulama |
|---|---|---|
| textbook | Ders kitabı tarzı CS metni (ön eğitim) | ≥150 kelime, doğru dil |
| cs_qa | Kısa/orta/uzun CS soru-cevap | JSON, doğru dil |
| code | Python görevi + çözüm + assert testleri | Testlerle çalıştırılır |
| smalltalk | 1–3 turlu küçük sohbet (Mergen kimliği) | JSON, doğru dil |
| persona | Rastgele persona kartıyla sohbet; kart sistem istemi olur | JSON, doğru dil |
| unknown | Bilinemeyecek sorular + dürüst "bilemem" | JSON, doğru dil |

### Tahmini maliyet (2026-12-09, istem ~300 token)
Plan: SFT ~95.000 örnek (~29M çıkış token), ön eğitim ders kitabı metni ~240M token.

| Model | Pilot (35 çağrı) | SFT | Ön eğitim (240M) |
|---|---|---|---|
| qwen/qwen4-35b-a3b | $0,003 | $4,55 | $36,72 |
| z-ai/glm-5.3-flash | $0,003 | $5,99 | $47,94 |
| deepseek/deepseek-v4.1-flash-1017 | $0,003 | $6,11 | $49,80 |
| mistralai/mistral-small-3.2-24b-instruct | $0,004 | $6,98 | $54,75 |

### Kullanım
Anahtar yalnız kullanıcının kendi terminalinde ortam değişkeni olarak verilir (dosyaya yazılmaz):
```powershell
$env:OPENROUTER_API_KEY = "..."
.\.venv\Scripts\python.exe scripts\gen_data.py --pilot --models deepseek/deepseek-v4.1-flash-1017,qwen/qwen4-35b-a3b --budget 1
```
Çıktılar `data/gen/*.jsonl`. Asıl üretim görev görev ve bütçeli: `--task persona --model ... --n 15000 --budget 3`.

## Ücretsiz LLM katmanları
Her sağlayıcıda **tek hesap**; çok hesapla kota aşmak koşullara aykırı (OpenRouter §7.3 açıkça yasaklıyor).

| Sağlayıcı | Ücretsiz kota (teyit edilmeli) | Çıktıyla eğitim |
|---|---|---|
| Mistral (Free mode) | Konsoldaki limit sayfası | Metin serbest; Apache-2.0 modeller kullanılır |
| OpenRouter `:free` | 50 istek/gün (10$ kredi varsa 1.000) | Modelin lisansına bakılır |
| Groq | 14 Aralık 2026'dan beri 10 istek/dk, 100 istek/gün | "Rakip hizmet" yasağı; gri alan |
| Cerebras | ~1M token/gün | "Rakip ürün" yasağı; gri alan |

Sıra: Mistral → OpenRouter `:free` → gerekirse Groq/Cerebras.
