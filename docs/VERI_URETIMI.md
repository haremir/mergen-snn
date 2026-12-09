# Veri üretimi: modeller, maliyet ve kullanım

Fiyatlar OpenRouter API'sinden 2026-12-09'da çekildi (USD, 1M token). Fiyatlar değişebilir; güncel liste için `python scripts/gen_data.py --list`.

## İzinli modeller (çıktısıyla eğitim serbest)
Lisanslar Hugging Face model kartlarından okundu. Liste kodda beyaz liste olarak tutulur (`src/mergen/datagen/client.py`); listede olmayan modelle üretim yapılamaz.

| Model | Lisans | Giriş $/1M | Çıkış $/1M | Not |
|---|---|---|---|---|
| deepseek/deepseek-v4.1-flash-1017 | MIT | 0,020 | 0,200 | Ucuz, güçlü; ilk aday |
| qwen/qwen4-35b-a3b | Apache-2.0 | 0,024 | 0,144 | En ucuz; ilk aday |
| z-ai/glm-5.3-flash | MIT | 0,042 | 0,184 | Ucuz; aday |
| openai/gpt-oss-20b | Apache-2.0 | 0,030 | 0,130 | Ucuz; Türkçesi pilotta görülecek |
| mistralai/mistral-small-3.2-24b-instruct | Apache-2.0 | 0,075 | 0,200 | |
| deepseek/deepseek-v4-flash | MIT | 0,090 | 0,180 | |
| qwen/qwen3.5-9b | Apache-2.0 | 0,085 | 0,125 | Küçük |
| openai/gpt-oss-120b | Apache-2.0 | 0,090 | 0,360 | |
| deepseek/deepseek-v4.1-flash | MIT | 0,120 | 0,480 | |
| qwen/qwen3-coder-next | Apache-2.0 | 0,120 | 0,800 | Kod için |
| mistralai/mistral-small-2603 | Apache-2.0 | 0,150 | 0,600 | |
| deepseek/deepseek-v3.2 | MIT | 0,280 | 0,420 | Kalite referansı |
| qwen/qwen3-235b-a22b-2507 | Apache-2.0 | 0,090 | 0,550 | Kalite referansı |
| deepseek/deepseek-r1-0528 | MIT (distilasyon açıkça serbest) | 0,500 | 2,150 | Pahalı, akıl yürütme |

**Kullanılmayanlar:** Gemma (çıktısıyla eğitilen model Gemma türevi sayılır), Llama, GLM-5.3 (özel lisans), Nemotron (NVIDIA lisansı), MiniMax (topluluk lisansı), Qwen2.5-72B (Qwen lisansı), kapalı modeller (Claude, GPT, Gemini, qwen-plus/max/flash, codestral), `~...-latest` takma adları (hangi model olduğu belirsiz).

## Tahmini maliyet
Varsayım: istem ~300 giriş token; çıkış, görev başına tahmini uzunluk. Akıl yürüten modeller "düşünme" token'larını da çıkış olarak faturalandırabilir; gerçek rakamı pilot gösterecek.

Planlanan hacim:
- **SFT:** cs_qa 10.000 çağrı (5 çift/çağrı ≈ 50.000 örnek), kod 15.000 (testi geçenler kalır), küçük sohbet 10.000, persona 15.000, bilinmez 3.000 (4 örnek/çağrı). Toplam ~29M çıkış token, **~95.000 örnek**.
- **Ön eğitim (ders kitabı metni):** 300.000 bölüm × ~800 token ≈ **240M token**.

| Model | Pilot (35 çağrı) | SFT | Ön eğitim (240M) |
|---|---|---|---|
| qwen/qwen4-35b-a3b | $0,003 | $4,55 | $36,72 |
| z-ai/glm-5.3-flash | $0,003 | $5,99 | $47,94 |
| deepseek/deepseek-v4.1-flash-1017 | $0,003 | $6,11 | $49,80 |
| mistralai/mistral-small-3.2-24b-instruct | $0,004 | $6,98 | $54,75 |
| openai/gpt-oss-120b | $0,007 | $11,85 | $94,50 |
| deepseek/deepseek-v3.2 | $0,009 | $16,61 | $126,00 |
| qwen/qwen3-235b-a22b-2507 | $0,010 | $17,35 | $140,10 |

## Görevler
| Görev | Ne üretir | Doğrulama |
|---|---|---|
| textbook | Ders kitabı tarzı CS metni (ön eğitim) | ≥150 kelime, doğru dil |
| cs_qa | Kısa/orta/uzun karışık CS soru-cevap | JSON, doğru dil |
| code | Python görevi + çözüm + assert testleri | Çözüm testlerle **çalıştırılır**, geçmeyen atılır |
| smalltalk | 1–3 turlu küçük sohbet (Mergen kimliği) | JSON, doğru dil |
| persona | Rastgele persona kartıyla 1–3 turlu sohbet; kart sistem istemi olur | JSON, doğru dil |
| unknown | Bilinemeyecek sorular + dürüst "bilemem" cevapları | JSON, doğru dil |

Değerlendirme seti (`data/eval/`) bu üretime hiçbir zaman girmez.

## Kullanım
Anahtarı yalnız kendi terminalinde ortam değişkeni olarak ver (dosyaya yazma):
```powershell
$env:OPENROUTER_API_KEY = "..."
```
1. Pilot (birkaç model, her görevden birkaç örnek, kuruş düzeyinde):
   ```powershell
   .\.venv\Scripts\python.exe scripts\gen_data.py --pilot --models deepseek/deepseek-v4.1-flash-1017,qwen/qwen4-35b-a3b,z-ai/glm-5.3-flash --budget 1
   ```
2. Çıktılar `data/gen/*.jsonl`. Kalite karşılaştırılıp model seçilir.
3. Asıl üretim, görev görev ve bütçeli: `--task persona --model ... --n 15000 --budget 3`. Kaldığı yerden devam eder.
4. SFT dosyası: `scripts/build_sft_data.py` `data/gen` klasörünü otomatik ekler (persona kartları sistem istemi olarak korunur).
