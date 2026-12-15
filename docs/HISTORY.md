# Mergen-SNN Proje Tarihçesi

Projenin aşamaları ve alınan kararlar burada yaşar. Her yeni karar en alttaki tarihli bölüme eklenir. Ayrıntılı eski mimari kararlar: [DECISIONS.md](DECISIONS.md). Güncel plan: [YOL_HARITASI.md](YOL_HARITASI.md).

**Hedef:** Türkçe + İngilizce konuşan, kod yazan, CS odaklı ama küçük sohbet de yapabilen SNN tabanlı küçük dil modeli → RAG → araç çağırma → Raspberry Pi 3 → basit insansı robot.

---

## Aşamalar (özet)

| Aşama | Tarih | Ne yapıldı | Sonuç / ders |
|---|---|---|---|
| Stage 1 | 2026-10-27 | SNN ile MNIST, DirectML; SGD seçildi | Altyapı doğrulandı |
| Stage 2 | 2026-10-28 | Karakter seviyesinde SNN dil modeli (275K) | Plato; ölçek ve BPE gerekli |
| Stage 3 | 2026-10-28/29 | Byte-level BPE (8192), 3–14M BpeSNNLM, Cython/AVX2 çekirdekler | Rust çekirdeği %18 daha hızlı (ADR 09) |
| Stage 4 | 2026-10-30 | 8,9M SNN, Colab T4; ilk SFT ve Gradio arayüzü | Türkçe/kod korpusu genişletildi |
| Stage 5 | 2026-10-31 / 11-04 | 16K BPE tokenizer v2, 21M model, dengeli v3 veri karışımı | TPU/Kaggle denemeleri |
| Stage 6 | 2026-11-04 / 11-10 | 50M SNN, **spike düzenleyicisi** (hedef %15–25, nöron başına + ölü nöron cezası), sqlite-vec ile yerel RAG hattı | Spike oranı canlı tutuldu |
| Stage 7 | 2026-11-25 | 10M Spike Transformer (SSA) | Spike oranı ~%46 |
| Stage 8 | 2026-11-26 / 12-01 | 100M hibrit (float Q/K, spike V, spiking SwiGLU), 128 bağlam, 2B token | `lif3` 1-bit çıkış darboğazı, kısa bağlam |
| Stage 9 | 2026-12-08 / 12-09 | 107M v2: RoPE, float FFN çıkışı, weight tying, **4096 bağlam**, token ekseninde zar (β=0,5), hızlı spike + compile (26k→~122k tok/s, A100) | Val loss 2,527; spike %7 (düzenleyici kapalı) |
| Stage 9 SFT | 2026-12-09 | 70,5k örnek (OASST2 + Türkçe Alpaca/CodeAlpaca), 2 epoch | Val 2,206; biçim öğrenildi, anlam zayıf |

---

## 2026-12-08 — Stage 9 eğitimi
- Bağlam 4096 seçildi (8192 Pi 3'e sığmaz). Zamansal zar: u_t = β·u_{t-1} + x_t, sıfırlama yok (makalede "tam LIF değil" diye belirtilmeli).
- Colab yalnız harunemirhan826 hesabıyla; çok hesap döndürme Colab kurallarına aykırı, eski orkestratör kullanılmaz.
- Colab keep-alive ve sonuç indirme scriptleri (`colab_start/keepalive/sync.py`). Eğitim ~4,6 saat, ~44 birim.
- `scripts/.google_auth_state.json` GitHub'a hiç gönderilmemiş olduğu doğrulandı, `.gitignore`'a eklendi.

## 2026-12-09 — SFT, lisans ve veri kararları
- **Claude çıktısıyla eğitim yok:** Anthropic Kullanım Politikası ve Tüketici Koşulları çıktıyla model eğitmeyi yasaklıyor. Aynı ilke: GPT, Gemini ve diğer kapalı modeller de yok.
- **Gemma yok:** çıktısıyla eğitilen model Gemma türevi sayılıyor ve Gemma koşulları bulaşıyor. Llama ve özel lisanslı modeller de yok.
- Açık veri: OASST1/2 (Apache-2.0) alındı; Türkçesi yalnız 37 mesaj. Türkçe için Turkish-Alpaca ve Turkish-CodeAlpaca kullanıldı (kullanıcı kararı; Alpaca kaynağı OpenAI ile üretildiği için risk kabul edildi). Dolly-15k (CC BY-SA) ve üretim yöntemi belirsiz setler alınmadı.
- SFT: 70.511 eğitim + 1.458 doğrulama, A100'de ~15 birim (bir kısmı Drive onayını beklerken boşa gitti → scriptler artık "onaydan sonra Enter'a bas" diyor).
- Sohbet sistem istemi SFT verisiyle aynı yapıldı.

## 2026-12-09 — Yol haritası kararları
- **Model boyutu:** 100–150M. 500M Pi 3'e (1 GB RAM) sığmaz ve bütçeyi aşar. Kullanıcının tercihi de küçük modelle başarı.
- **Sıra:** 1) düzgün konuşma → 2) veri → 3) RAG → 4) araç çağırma. Not: küçük modelde düzgün konuşmanın yolu veri kalitesinden geçtiği için 1 ve 2 iç içe.
- **Kapsam:** CS odaklı ama keskin çizgi yok; küçük sohbet yapabilir, bilmediği şeyde uydurmaz.
- **Persona:** persona kartı sistem isteminde (üslup), persona hafızası RAG'de (içerik). Çok çeşitli kartlarla SFT verisi gerekir.
- **Hesaplama:** yalnız Colab; Kaggle yok. Öğrenci kampanyasıyla 90 gün geçerli 100 birim alındı (aylık yenilenmiyor); gerektikçe kullandıkça öde ile bakiye yüklenecek. Bakiye bu tarihte 7,76 birim.
- **Veri:** kullanıcı elle yazmaz; eksik veri OpenRouter üzerinden lisansı serbest açık modellerle üretilir (DeepSeek MIT, Qwen Apache-2.0, GLM-5.3-Flash MIT, gpt-oss Apache-2.0, Mistral Small Apache-2.0). Ayrıntı: [VERI_URETIMI.md](VERI_URETIMI.md).
- Stage 8 dönemindeki DeepSeek mimari notu incelendi: önerdiği düzeltmelerin hepsi Stage 9'da yapılmış; 512 bağlam önerisi yerine 4096 kaldı. Spike oranını yüksek tutan şey o mimari değil, Stage 6'daki düzenleyiciydi.

## 2026-12-09 — Aşama 0 (bedava, PC)
- Spike düzenleyicisi v2 modele bağlandı (katman oranı hedefi + isteğe bağlı ölü nöron cezası; varsayılan kapalı).
- 100 istemlik sabit değerlendirme seti (`data/eval/prompts_v1.jsonl`) ve `scripts/eval_model.py`. Eğitime asla girmez.
- Üretim ayarı taraması: tekrar döngüsü ayarla çözülüyor (sıcaklık 0,7, tekrar cezası yalnız üretilen kısma); anlam sorunu modelin ve verinin sınırı. Taban çizgisi: [DEGERLENDIRME.md](DEGERLENDIRME.md).
- Veri üretim kodu yazıldı (`scripts/gen_data.py`, `src/mergen/datagen/`): lisans beyaz listesi, USD bütçe sınırı, kaldığı yerden devam, kod örnekleri testleriyle çalıştırılarak doğrulanıyor. API anahtarı bekleniyor.

## Mutabık kalınan sonraki adımlar (2026-12-09)
1. OpenRouter anahtarı gelince **pilot** (birkaç model, kuruş düzeyinde) → kalite karşılaştırması → model seçimi.
2. **Veri üretimi:** SFT (~95k örnek: CS soru-cevap, testli kod, küçük sohbet, persona, "bilemem") ve ön eğitim için ders kitabı metni (~240M token). Maliyet tahmini SFT için ~$5–7, ön eğitim metni için ~$37–50 (en ucuz modellerle).
3. Veri tamamlanınca **10–20M parametrelik küçük model** eğitilip değerlendirme setiyle ölçülür. Bu deney aynı zamanda ablasyondur: spike düzenleyicisi açık/kapalı, dense kontrol.
4. Küçük modelde reçete doğrulanınca **büyük model (100–150M)** eğitilir.
5. Ardından RAG (persona hafızası dahil) ve araç çağırma.

## 2026-12-15 — Bütçe: önce LLM'siz açık veri
- 30–50 USD bile bütçeyi zorladığı için önce LLM kullanmadan açık veri toplanır; ayrıntı [ACIK_VERI.md](ACIK_VERI.md).
- Kod verisi dosya başına lisansla izin verici olanlarla değiştirilecek (eski CodeParrot verisi lisans karışık).
- LLM üretimi ikinci aşamada, önce ücretsiz katmanlarla (Mistral, OpenRouter `:free`). Her sağlayıcıda tek hesap: çok hesapla kota aşmak koşullara aykırı.
- Groq ücretsiz katmanı 14 Aralık 2026'da 100 istek/güne düştü.
- Hedef **5B token** seçildi (10B tek koşuda ~22 USD; 3 tekrar planıyla fazla). Toplama `scripts/build_pretrain_v4.py` ile başlatıldı; kaynaklar ve kotalar [ACIK_VERI.md](ACIK_VERI.md).
- 2026-12-16: v4 toplandı ve karıştırıldı: **4,99B eğitim token'ı** (`bpe_train_v4.bin`, ~10 GB) + 11,4M doğrulama token'ı (kaynak başına ayrı dosyalar da var). Yerel PC'de ~75 dk, 4 paralel süreç, ücretsiz. arXiv CS özetleri ve yerel belgeler tükendiği için kotanın biraz altında kaldı.
- 2026-12-16: Küçük model deneyleri hazırlandı ([KUCUK_MODEL.md](KUCUK_MODEL.md)): ~17M, 1B token, üç koşu (düzenleyicili hibrit, hibrit, dense), alan bazında doğrulama. CPU duman testinde ortaya çıkan PyTorch 2.4 `F.pad` geri yayılım hatası `torch.cat` ile giderildi (sonuç aynı). Düzenleyici açıkken spike oranı ~%21'de kaldı.
