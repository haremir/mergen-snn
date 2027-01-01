# Mergen-SNN Proje Hafızası

Bu belge projenin tek hafızasıdır: amaç, değişmez kurallar, eğitilen her model, her mimari karar ve gerekçesi, ölçümler, başarısızlıklar ve sıradaki adımlar burada durur. İleride makalenin temeli olacağı için hiçbir bilgi silinmez; geçersiz kalan karar "yerini aldı" diye işaretlenir ve neden değiştiği yazılır.

**Güncelleme kuralı:** Her deney, karar, model veya kod tabanında yapısal değişiklikten sonra ilgili bölüm ve en alttaki günlük güncellenir (ayrıntı: [AGENTS.md](AGENTS.md)). Çalıştırma komutları [docs/CALISTIRMA.md](docs/CALISTIRMA.md), veri kaynakları ve lisanslar [docs/VERI.md](docs/VERI.md) dosyasındadır.

İçindekiler:
1. Amaç ve araştırma sorusu
2. Değişmez kurallar
3. Model kütüğü
4. Mimarinin evrimi
5. Karar kaydı
6. Deneyler ve ölçümler
7. Veri ve tokenizer geçmişi
8. Hesaplama altyapısı ve maliyet
9. Kod tabanı geçmişi ve arşiv
10. Bilinen sorunlar ve teknik borç
11. Açık sorular ve sıradaki adımlar
12. Günlük

---

## 1. Amaç ve araştırma sorusu

**Araştırma sorusu:** Spiking Neural Network (SNN) tabanlı, tek alana (bilgisayar bilimleri) odaklanan küçük bir dil modeli, ana çalışma ortamı edge cihazlar (Raspberry Pi 3 sınıfı kartlar) olacak şekilde geliştirilebilir mi ve orada verimli kullanım sağlayabilir mi?

**Hedef ürün:** Pi 3 üzerinde yaşayan, Türkçe ve İngilizce sohbet edebilen, kod yazabilen, alanında uzman, araç çağırabilen (tool calling) bir model. Sonraki hedef 30–40 cm boyunda basit bir insansı robot.

**Mimari hedef (K38–K40, kullanıcı 2026-12-24):** taban model konuşur, okuduğunu anlar, akıl yürütür ve araç çağırır; alana has bilgi LoRA ile takılan parçaya yüklenir; alanın tüm bilgisi RAG benzeri dış bellekte yönetilir. Alan değişimi = LoRA + veritabanı değişimi.

**Kapsam:** Bilgisayar bilimleri odaklı, ama keskin çizgi yok. Selamlaşma ve kısa sohbet yapabilir; bilmediği konuda uydurmak yerine "emin değilim" der.

**Proje bilgisi:** Harun Emirhan Bostancı; KTÜ BAP (BAP15) başvurusu (danışman ve başvuru ayrıntıları `docs/bap/` altında, depoya girmez). Depo: github.com/haremir/mergen-snn (herkese açık). Ad, Türk mitolojisindeki akıl ve bilgelik tanrısı Mergen'den gelir.

**Başarı ölçütü (tezin kanıtı):** Yalnız doğrulama kaybı değil. SNN'in edge cihazda dense modele göre ölçülebilir hız, bellek veya enerji avantajı sağlaması ve bunu kabul edilebilir kalite kaybıyla yapması gerekir. Avantaj gerçek donanımda ölçülmeden iddia edilmez.

---

## 2. Değişmez kurallar

Bu kurallar her araç ve her oturum için geçerlidir. Değiştirmek yalnız kullanıcı kararıyla olur ve buraya tarihiyle yazılır.

| Kural | Gerekçe | Tarih |
|---|---|---|
| **SNN kimliği korunur.** Dense model yalnız kontrol (karşılaştırma) ve gerekirse distilasyon öğretmeni olarak kullanılır; SNN'i bırakıp dense'e geçen öneri yapılmaz. | Projenin araştırma sorusu SNN'in edge'deki değeri. Dense'e geçmek "kaçtığımız adamlara dönüşmek" olur (kullanıcı). | 2026-12-21 |
| Claude, GPT, Gemini ve diğer kapalı modellerin çıktısıyla eğitim verisi üretilmez. | Anthropic Kullanım Politikası ve Tüketici Koşulları çıktıyla model eğitimini yasaklıyor; diğerlerinde de benzer kısıt var. | 2026-12-09 |
| Gemma, Llama ve özel lisanslı modellerin çıktısı kullanılmaz. Yalnız MIT/Apache-2.0 gibi çıktı hakkı serbest modeller (beyaz liste kodda). | Gemma'da çıktısıyla eğitilen model "türev" sayılıyor; lisans bulaşır. | 2026-12-09 |
| Colab yalnız tek hesapla (harunemirhan826) kullanılır. Çok hesap döndürme, kota atlatma yapılmaz; bu kural ücretsiz LLM sağlayıcıları için de geçerli. | Colab ve sağlayıcı koşullarına aykırı; hesap kapatılma riski. Stage 5–8 dönemindeki çok hesaplı orkestratörler bu yüzden bırakıldı. | 2026-12-08 |
| API anahtarı, parola, OAuth kodu ve oturum dosyaları depoya girmez; ajanlar bunları yazmaz, kullanıcı kendi terminalinde girer. | Depo herkese açık. | 2026-12-08 |
| Fiyat ve kota tahminle söylenmez; ölçülür veya kaynağından okunur. Varsayım yerine sorulur. | Kullanıcı tercihi. | 2026-12-09 |
| Silme, taşıma gibi geri dönüşü zor işlemlerden önce kullanıcıya sorulur. | Kullanıcı tercihi. | 2026-12 |
| Colab birimi boşa harcanmaz: veri hazır, kod test edilmiş, izleme kurulmuş olmadan oturum açılmaz. | Bütçe kısıtı. | 2026-12-08 |
| BAP raporu resmi dille yazılır. | Kurum şartı. | 2026-12 |
| Değerlendirme seti (`data/eval/`) hiçbir eğitime girmez. | Sızıntısız ölçüm. | 2026-12-09 |

---

## 3. Model kütüğü

Her model bir kimlik (M01, M02…) alır; makalede bu kimlikler kullanılır. "Dosya öneki", `checkpoints/` altındaki dosya adlarıdır.

**Karşılaştırma uyarısı:** Kayıplar farklı tokenizer, farklı doğrulama seti ve farklı bağlam uzunluklarıyla ölçüldü. Yalnız aynı satır grubundakiler doğrudan karşılaştırılabilir: M10–M12 kendi aralarında (v4 doğrulama, 4096 bağlam, 1B token) M13–M16 kendi aralarında (aynı doğrulama, 250M token, farklı öğrenme oranı planı) ve M17–M19 kendi aralarında (K45 karışımı, orantılı taban doğrulaması, 200M token).

| ID | Tarih | Dosya öneki | Mimari | Parametre | Veri / tokenizer | Bağlam | Donanım | Sonuç | Ders |
|---|---|---|---|---|---|---|---|---|---|
| M01 | 2026-10-27 | (mnist) | 784→100→10, iki LIF katmanı, 25 zaman adımı, rate kodlama | 79,5K | MNIST | — | RX 580 (DirectML) | Test doğruluğu %93,8 (Adam) / %93,79 (SGD) | SNN altyapısı çalışıyor; DirectML'de SGD seçildi |
| M02 | 2026-10-28 | lm | CharSNNLM: Embedding → 2×LIF → FC, sabit 32 karakter pencere | 275K | 92 MB CS derlemi, karakter (530 sembol) | 32 karakter | CPU (DirectML'den 8× hızlı) | Val 2,66 (PPL 13,35), 102.756 adım, ~71 dk | Kelime köklerini öğrendi, plato; kapasite ve BPE gerekli |
| M03 | 2026-10-28/29 | bpe_lm | BpeSNNLM (Mergen-Pico): Embedding → FC → LIF → FC → LIF → çıkış; dikkat yok, bağlam yalnız zar potansiyeliyle | 3,4M (bağlı) / 6,6M | v2 derlemi, byte-level BPE 8192 | 32 token | CPU + Cython LIF çekirdeği | Kayıtlı val sonucu yok | Cython LIF yazıldı; Cython GEMM PyTorch'tan yavaş çıktı (bkz. 6.5) |
| M04 | 2026-10-30 | small_lm | BpeSNNLM büyütülmüş | 8,9M | Türkçe ve kodla genişletilmiş derlem, BPE 8192 | 32 token | Colab T4 | Train 5,81, val 9,08 | Val train'den çok yüksek: doğrulama dağılımı farklı; ilk SFT ve Gradio arayüzü burada |
| M05 | 2026-10-31 / 11-04 | stage5_21m | BpeSNNLM | 21,8M | v3 dengeli karışım, BPE 16384 (v2) | 128 token | TPU v5e denemeleri, Colab T4, Kaggle | Val 5,13 | 16K tokenizer v2 burada doğdu (hâlâ kullanılıyor) |
| M06 | 2026-11-04 / 11-10 | stage6_50m | BpeSNNLM, gizli 1400, β 0,97, eşik 0,5, **spike düzenleyicisi** (nöron başına hedef + ölü nöron cezası) | 49,8M | v3 (936M token) | 128 token | Kaggle | En iyi val 4,30 (4. epoch), son 4,17 (8. epoch) | Düzenleyici spike oranını canlı tuttu; dikkatsiz mimari tavana vurdu |
| M07 | 2026-11-25 | stage7_spike_transformer_10m | Spike Transformer: Spiking Self-Attention (SSA) + spiking SwiGLU | 11,0M | v3 | 128 token | Colab | Val 7,79, spike ~%46 | Tam spike dikkat kaliteyi çok düşürdü |
| M08 | 2026-11-26 / 12-01 | stage8_hybrid_100m | Hibrit v1: float Q/K, spike V, spiking SwiGLU, öğrenilen konum, `lif3` 1-bit FFN çıkışı | 100,8M | v3c (1,88B token görüldü) | 128 token | Colab A100 (bf16, SDPA) | Val 2,18 | `lif3` 1-bit çıkış bilgi darboğazı; 128 bağlam kısa |
| M09 | 2026-12-08/09 | stage9b_hybrid_100m | Hibrit v2: RoPE, float FFN çıkışı, ağırlık bağlama, token ekseninde zar (β=0,5) | 107M | v3c (2,0B token) | 4096 | Colab A100, ~4,6 saat, ~44 birim | Val 2,527, spike ~%7 (düzenleyici kapalı) | Hızlı spike + compile ile 26k→~122k tok/s |
| M09-SFT | 2026-12-09 | stage9b_hybrid_100m_sft | M09 + SFT | 107M | 70,5k örnek (OASST2 + Türkçe Alpaca/CodeAlpaca), 2 epoch | 4096 | A100, ~15 birim | SFT val 2,206 | Sohbet biçimini öğrendi, anlam zayıf (bkz. 6.1) |
| M10 | 2026-12-18 | s1_hybrid_reg | Hibrit v2 küçük + oran düzenleyicisi (hedef %20, ölü nöron alt sınırı %2) | 16,9M | v4'ün ilk 1B token'ı | 4096 | Colab L4 | Val 3,078, spike %20 | Düzenleyici kalite kazandırmadı, ölü nöronu önledi |
| M11 | 2026-12-19 | s1_hybrid | Hibrit v2 küçük, düzenleyicisiz | 16,9M | v4 1B | 4096 | Colab L4 | Val 3,053, spike ~%6–11, nöronların %6'sı ölü | Kendiliğinden seyrekleşti ama ölü nöron oluştu |
| M12 | 2026-12-19 | s1_dense | Hibrit v2 küçük, `spiking: false` (kontrol) | 16,9M | v4 1B | 4096 | Colab L4 | Val 2,704 | SNN ile arada ~0,35 fark; SNN'in kalite bedeli |
| M13 | 2026-12-22 | s2_l8 | `MergenLM` spike girişli (K30), işaretli S=8, aktiflik hedefi %15 | 16,9M | v4 ilk 250M | 4096 | Colab L4 | Val 4,797, aktiflik ~%16 | Dense ile fark 1,78: bu düzen bu haliyle kabul edilemez (6.8) |
| M14 | 2026-12-22 | s2_l1 | M13, S=1 (−1/0/+1) | 16,9M | v4 250M | 4096 | Colab L4 | Val 5,089 | S=1 → 8 kazancı 0,29 |
| M15 | 2026-12-23 | s2_l32 | M13, S=32 | 16,9M | v4 250M | 4096 | Colab L4 | Val 4,811 | S=8'den farksız; 8'in üstü kazandırmıyor |
| M16 | 2026-12-23 | s2_dense | M13 reçetesi, `spiking: false` (kontrol) | 16,9M | v4 250M | 4096 | Colab L4 | Val 3,022 | Karşılaştırma tabanı |
| M17 | 2026-12-30 | p_a34m | `MergenLM` a6, 512 boyut × 8 blok (K46) | 34,1M | K45 taban karışımının ilk 200M token'ı | 4096 | Colab A100, ~10 dk, 322k tok/s | Val 3,781; alan ölçümü (1024 bağlam) base 3,714 / tr 3,972 / en 4,256 / qa 4,020; aktiflik ~%17 | En hızlısı; B'den iyi, C'den 0,05 geride |
| M18 | 2026-12-30 | p_b53m | a6, 512 × 14 (K46) | 53,4M | aynı 200M | 4096 | A100, ~17 dk, 199k tok/s | Val 3,806; base 3,749 / tr 3,999 / en 4,279 / qa 4,037 | Derinlik (8 → 14 blok) kazandırmadı, A'nın gerisinde |
| M19 | 2026-12-30 | p_c110m | a6, 640 × 20 (K46) | 109,7M | aynı 200M | 4096 | A100, ~33 dk, 101k tok/s | Val 3,805; base 3,665 / tr 3,928 / en 4,220 / qa 3,957 | 3,2 kat parametre, A'ya göre yalnız ~0,05 kazanç (200M token'da) |
| M20 | 2027-01-01 | b1_a34m | a6, 512 × 8 (K48) | 34,1M | K45 taban karışımının tamamı, 1,786B token (54.500 adım) | 4096 | Colab L4 (A100 yoktu), 6 sa 26 dk, 79k tok/s | Val 3,261 (eğitim içi; adım 50.000'de base 3,195 / tr 3,396 / en 3,278 / qa 3,207); yerel alan ölçümü (1024 bağlam, M17 ile aynı parçalar) base 3,219 / tr 3,430 / en 3,737 / qa 3,467; aktiflik %17,8; PC CPU 4 iş parçacığı: üretim 64,9 tok/s, okuma 3.066 tok/s, int8 33 MB | M17'ye göre her alanda ~0,5 iyi. Metin akıcı ve dilbilgisine uygun, anlam tutarlılığı zayıf; SFT'siz beceriler ~0 (araç çağrısı 0/51, okuma F1 < 0,01), beklenen |
| M21 | 2027-01-01 | b1_a34m_epoch1_sft | M20 + SFT (K49), lr 1e-4, 2 tur, batch 4 × 2048 | 34,1M | SFT v3: 30.066 örnek, 3,9M eğitilen token × 2 | 2048 | Colab T4 (A100/L4 yoktu; batch 8 bellek taşırdı), 2 sa 32 dk, ~1,5 adım/s | SFT doğrulama (yalnız asistan tokenları) 2,98 → 2,39 (1. tur) → 2,34. Araç çağrısı (`tools_v1`, görülmemiş şemalar): biçim tek çağrı %52 / paralel %89, doğru ad %12, tam eşleşme 0; araç gerekmeyen 8/8, eksik bilgi 3/6, netleştirme 1/6. Okuma (sohbet biçimi): XQuAD-tr F1 0,012, doğru belge %11,5, cevabı olan soruda "belgelerde yok" %62; SQuAD F1 0,017, "yok" %94. Alan kaybı (ham metin) base 3,70 / tr 3,94 / en 4,12 / qa 4,02 (M20'den ~0,4–0,5 kötü, beklenen kayma) | Sohbet biçimi ve araç çağrısı biçimi öğrenildi (liste, selamlama, `<tool_call>` JSON); içerik tutarsız ve tekrara düşüyor, okumada aşırı "belgelerde yok". GRPO (K50) için ödül alınabilecek taban var: biçim doğru, ad/argüman zayıf |

Ek denemeler: `mergen_sft.pt` (M03 üzerine 24 adımlık SFT denemesi), `stage5_21m_sft.pt` (M05 üzerine kısa SFT), `stage8_hybrid_100m_sft.pt` (M08 SFT). Kayda değer sonuç üretmediler.

Hâlâ yerelde duran ağırlıklar: her modelin `best` / `final` / `sft` kaydı. M01–M08'i yüklemek için arşiv etiketindeki kod gerekir (bölüm 9).

---

## 4. Mimarinin evrimi

**Stage 1–2 (Ekim 2026): SNN temelleri.** MNIST ile LIF nöronları ve surrogate gradient doğrulandı. Karakter seviyesinde SNN dil modeli 275K parametrede plato yaptı; dil için en az ~10M parametre ve alt-kelime tokenizer gerektiği görüldü.

**Stage 3–6 (Ekim–Kasım): Dikkatsiz SNN (BpeSNNLM).** Gömme → doğrusal → LIF → doğrusal → LIF → çıkış. Bağlam yalnız zar potansiyelinin token'dan token'a taşınmasıyla tutuluyordu, dikkat mekanizması yoktu. 3,4M'den 50M'e büyütüldü. Stage 6'da nöronlar ölmeye başladı (eşik 1,0); eşik 0,5'e indi ve nöron başına hedef oran + asimetrik ölü nöron cezası eklendi. Kayıp 50M'de ~4,2'de tıkandı: dikkatsiz mimarinin tavanı.

**Stage 7 (Kasım sonu): Tam spike Transformer.** Spiking Self-Attention (Spikformer/SpikeGPT tarzı). Spike oranı ~%46'ydı ama kalite kötüydü (val 7,79): Q/K'nin ikili olması dikkat skorlarını bozuyor.

**Stage 8 (Kasım–Aralık): Hibrit v1.** Q ve K float (dikkat skorları doğru kalsın), V ikili spike, FFN spiking SwiGLU. 100M, 128 bağlam. Sorunlar: FFN çıkışındaki `lif3` 1-bit darboğaz; öğrenilen konum gömmesi; 128 bağlam kısa.

**Stage 9 (Aralık): Hibrit v2 (güncel kod).** `lif3` kaldırıldı (FFN çıkışı float), RoPE, ağırlık bağlama (10 blok), 4096 bağlam, zar potansiyeli token ekseninde taşınıyor: u_t = β·u_{t−1} + x_t, sıfırlama yok (makalede "tam LIF değil" diye belirtilmeli). Snntorch yerine hızlı spike fonksiyonu + torch.compile ile 26k → ~122k tok/s.

**Aşama 2b (Aralık): 17M reçete deneyleri.** Aynı v2 mimarisi üç biçimde: düzenleyicili, düzenleyicisiz, dense. Bulgu: SNN ile dense arasında ~0,35 kayıp farkı ve CPU ölçümünde spike'ların hesabın yalnız %14'üne dokunduğu (bölüm 6.4).

**Güncel v2 mimarisinde spike'ların yeri:**
- Dikkat: Q, K float + RoPE; V = spike(zar(W_v·x)); çıkış W_o float.
- FFN: a = spike(zar(W_1·x)), b = spike(zar(W_2·x)), h = a·b (ikili VE), çıkış W_3·h float.
- Yani ikili giriş alan büyük çarpımlar yalnız W_3 ve dikkatin V ile ağırlıklı toplamı. W_q, W_k, W_v, W_o, W_1, W_2 ve çıkış katmanı float giriş alıyor.

**Aşama 3 (2026-12-22): spike girişli mimari (kod hazır, eğitilmedi).** Kod `MergenLM` (`src/mergen/models/mergen_lm.py`), `spike_mode: inputs`. Her büyük doğrusal katmanın girişi spike:
- Dikkat: s = spike(LN(x)) → W_q, W_k, W_v (ortak giriş); Q·K skorları ve softmax float; dikkat çıkışı → spike → W_o.
- FFN: s = spike(LN(x)) → W_1, W_2; g = silu(W_1 s)·(W_2 s) → spike → W_3. VE darboğazı kalktı.
- Çıkış katmanı: spike(LN(x)) → W_head (17M'de hesabın %37'si buradaydı).
- **Çok seviyeli spike:** nöron token başına 0..S spike atar (`spike_levels`); `spike_signed` ile −S..S (uyarıcı ve baskılayıcı spike). Değer = spike sayısı × eşik; çıkarımda "aktif satırı sayıyla tart ve topla" ya da S sanal zaman adımında ikili spike olarak çalışır (SpikeYOLO'daki tamsayı eğitim / spike'a açılan çıkarım fikri). S=1 işaretsiz klasik ikili spike'tır.
- Vekil türev: en yakın basamak sınırına göre atan; S=1'de eski ikili spike'la birebir aynı.
- Testle güvence: tüm doğrusal katman girişleri eşiğin tamsayı katı ve |değer| ≤ S; KV cache'li üretim tam ileri geçişle aynı (S=32 dahil).
- Eski düzen `spike_mode: v_ffn` olarak korunur; M09–M12 kayıtları yeni kodda eski kodla bit bit aynı çıktıyı veriyor (doğrulandı).

---

## 5. Karar kaydı

Durum: **Geçerli**, **Yerini aldı** (yerine geçen kararla), **Kapandı**.

| # | Tarih | Karar | Gerekçe ve alternatifler | Durum |
|---|---|---|---|---|
| K01 | 2026-10-27 | DirectML'de optimizatör SGD (momentum 0,9, foreach=False) | Adam, DirectML'de `aten::lerp` desteklenmediği için her adımda CPU'ya düşüyordu; SGD aynı doğrulukta (%93,79) ve %5 hızlı. | Kapandı: DirectML bırakıldı (K22), eğitim AdamW ile GPU'da |
| K02 | 2026-10-27 | Karakter LM'de One-Hot → LIF ile başla, alt-kelimede Embedding → Spike | Hızlı prototip ve seyrekliği doğrudan görmek. | Kapandı |
| K03 | 2026-10-27 | Önce sabit pencereli spiking RNN, sonra Spikformer/SpikeGPT tarzı | Aşamalı karmaşıklık. | Yerini aldı: K14 (hibrit dikkat) |
| K04 | 2026-10-28 | Stage 2'de CPU (DirectML'den 8× hızlı: 61 ms'ye karşı 492 ms/adım) | 32 adımlık ardışık LIF döngüsü GPU'da paralelleşmiyor, çekirdek başlatma yükü kazancı yutuyor. | Kapandı |
| K05 | 2026-10-28 | Klasik Transformer yerine SNN omurgası | Olay tabanlı seyrek ateşleme, çarpma yerine toplama, düşük enerji; tüketici donanımı ve edge hedefi. | **Geçerli** (proje kimliği; K25 ile pekiştirildi) |
| K06 | 2026-10-28 | En az ~10M parametre | 275K modelin platosu. | Kapandı (modeller büyüdü) |
| K07 | 2026-10-28 | Byte-level BPE tokenizer | Karakter seviyesi 32'lik pencerede 5–6 kelime görüyordu; BPE aynı pencerede 4–5 kat geniş anlam. | **Geçerli** (16K BPE v2) |
| K08 | 2026-10-29 | 500 adımda bir checkpoint, son 3 tutulur, `--resume`; uzun yerel eğitimde UPS | Kesintide ilerleme kaybı. | **Geçerli** (adım sıklığı config'te) |
| K09 | 2026-11-09 | LIF çekirdeğinde Rust (PyO3 + Rayon), Cython'dan aşamalı geçiş; uzun vadede saf Rust motor (Faz 3) | Rust %18 hızlı, bellek güvenli, derleme zinciri sade. | Faz 1–2 yerini aldı (eğitim GPU'ya geçti); **Faz 3 geçerli → K27** |
| K10 | 2026-11-05 | Eşik 1,0 → 0,5, nöron başına hedef oran + asimetrik ölü nöron cezası | Stage 6'da nöronlar ölüyordu. | Yerini aldı: K19 |
| K11 | 2026-11 | Kaggle ve TPU denemeleri | Ücretsiz GPU/TPU kotası. | Yerini aldı: K16 (yalnız Colab) |
| K12 | 2026-11 | Çok hesaplı Colab orkestratörü | Kotaları birleştirmek. | **Yerini aldı:** K15 (kurallara aykırı) |
| K13 | 2026-11-25 | Tam spike dikkat (SSA) denendi | SNN'in en saf hâli. | Kapandı: kalite çok düşük (M07) |
| K14 | 2026-11-26 | Hibrit dikkat: float Q/K, spike V | Dikkat skorları float kalınca kalite korunur. | **Geçerli** (yeniden değerlendirilecek, bölüm 11) |
| K15 | 2026-12-08 | Colab yalnız tek hesap | Koşullar. | **Geçerli** |
| K16 | 2026-12-09 | Hesaplama yalnız Colab; kullandıkça öde | Kaggle oturum yönetimi zahmetli; Colab CLI ile otomasyon. | **Geçerli** |
| K17 | 2026-12-08 | Bağlam 4096 | 8192 Pi 3'ün 1 GB belleğine sığmaz; 512 önerisi reddedildi. | **Geçerli** |
| K18 | 2026-12-08 | `lif3` kaldırıldı, FFN çıkışı float; RoPE; ağırlık bağlama | Stage 8'in bilgi darboğazı ve konum sorunu. | **Geçerli** |
| K19 | 2026-12-09 | v2 için katman oranı düzenleyicisi (hedef + isteğe bağlı ölü nöron cezası), varsayılan kapalı | Oranı ölçmek ve gerekirse korumak. | Değerlendirildi (M10–M11) → K26 |
| K20 | 2026-12-09 | Kapalı/özel lisanslı model çıktısıyla eğitim yok; beyaz liste | Lisanslar (bölüm 2). | **Geçerli** |
| K21 | 2026-12-09 | Model boyutu 100–150M | 500M Pi 3'e sığmaz, bütçeyi aşar. | Yeniden değerlendiriliyor (K28) |
| K22 | 2026-12-16 | RX 580 + DirectML ile yerel eğitim yok | Ölçüm ~2k tok/s; Colab L4'ün ~50'de biri. | **Geçerli** |
| K23 | 2026-12-15 | Ön eğitim verisi v4: 5B token, lisansı temiz açık kaynaklar, önce LLM'siz | Bütçe; 10B tek koşuda ~22 USD ve 3 tekrar planıyla fazla. | **Geçerli** |
| K24 | 2026-12-16 | Büyük modelden önce 17M ile reçete doğrulama (düzenleyicili / düzenleyicisiz / dense) | Ucuz ablasyon. | Tamamlandı (M10–M12) |
| K25 | 2026-12-21 | Dense yalnız kontrol ve öğretmen; "dense eğit + çıkarımda seyrelt" yolu reddedildi | SNN kimliği (bölüm 2). | **Geçerli** |
| K26 | 2026-12-21 | Oran hedefi zorlanmaz; yalnız ölü nöron sigortası (önerilen ara yol) | M11 kendiliğinden seyrek ama %6 ölü nöron; M10'da ölü yok ama %20 hedef enerji avantajını azaltıyor. | **Yerini aldı:** K33 (6.7: işaretli spike aktifliği kendiliğinden %70+; ölü nöron sigortası kalır, aktiflik hedefi eklendi) |
| K27 | 2026-12-21 | Eğitim PyTorch'ta (GPU) kalır; Pi için PyTorch'suz, Rust ile yazılmış çıkarım motoru | PyTorch spike'ları float çarpıyor, seyreklikten yararlanmıyor, ~400 MB çalışma zamanı yükü getiriyor. Seyrek "aktif satırları topla" CPU'da 3–11× hızlı (6.4). Rust tek ikili dosya, ARM'a kolay derlenir; K09 Faz 3'ün gerçekleşmesi. Cython Pi'de Python ister ve AVX2 kodu ARM'da derlenmez. | **Geçerli** |
| K28 | 2026-12-21 | 10B token'a çıkılmaz; 5B içinden en kaliteli ~2B CS ağırlıklı alt küme seçilir; ~50M son model değerlendirilir | 83 birim ≈ 30 saat L4 ≈ 107M ile ~2B token (6.4'teki hız tahmini). Darboğaz hesap; uzman model için kalite > hacim. | **Yerini aldı:** K39/K40 (2026-12-24). CS bilgisi ağırlıkta değil dış bellekte ve LoRA alan parçasında; taban model genel dil, okuma-anlama, akıl yürütme ve araç çağırma verisiyle eğitilir |
| K29 | 2026-12-22 | Depo temizliği: eski kod `arsiv-stage1-9` etiketinde, çalışma alanında yalnız güncel kod; tek hafıza belgesi (bu dosya) | Depo karmaşası ve eski kuralların unutulması. | **Geçerli** |
| K30 | 2026-12-22 | Spike'lar tüm büyük doğrusal katmanların girişine (çıkış katmanı dahil); çok seviyeli, isteğe bağlı işaretli spike | 6.4: güncel mimaride spike'lar hesabın yalnız %14'ündeydi ve VE darboğazı W_3 girişini aşırı seyreltiyordu. Alternatif "yalnız FFN'e spike" hesabın ~%40'ını dışarıda bırakırdı. | **Geçerli, sorgulanıyor:** 250M taramada dense ile fark 1,78 (6.8). Ablasyon (6.9): farkın en büyük kaynağı sıfırlamasız zar (β=0,5); β=0 + çıkış/Q-K float farkın %55'ini kapatıyor. Yeni düzen kullanıcıyla kararlaştırılacak |
| K31 | 2026-12-22 | Spike seviyesi S sabit değil, config ayarı; hedef cihazın kaldırabildiği ve kalitenin gerektirdiği değer seçilir (kullanıcı önerisi: Pi 3 için ör. 8, ileride daha güçlü kartta 32) | Kullanıcı kararı. Not: S hesabı değil aktivasyon bit genişliğini belirler (S=8 işaretli → 5 bit, S=32 → 7 bit); hesabı belirleyen aktiflik oranıdır (6.7). S çok büyürse model sıradan int8 nicemlenmiş dense ağa yaklaşır; SNN kimliği için S makul tutulur. S değişince yeniden eğitim (veya ince ayar) gerekir. | **Geçerli** |
| K33 | 2026-12-22 | Spike seviyesi taraması: S ∈ {1, 8, 32}, hepsi işaretli, aktiflik hedefi %15 (ağırlık 10) + ölü nöron sigortası (%2 alt sınır), aynı reçeteyle dense kontrol (s2_dense); her koşu 250M token (7630 adım), ısınma 500 adım. Kullanıcı onayı: 2026-12-22 | Ucuz eleme: tam 1B koşu ~8 birim, dört kısa koşu toplamı ~10 birim (tahmin). Kısa koşuda dense kontrol şart: M11/M12'nin 250M'deki değerleri farklı öğrenme oranı planından geldiği için karşılaştırılamaz. Aktiflik hedefi K26'nın yerini alır (6.7). S=8, kullanıcının Pi 3 için örnek değeri; S=32 ileride güçlü kart için. | **Tamamlandı** (2026-12-23, sonuç 6.8) |
| K36 | 2026-12-22 | Drive'sız yükleme parça dosyaları + tek birleştirme komutuyla yapılır; Drive moduna (1B dosya Drive'da, kullanıcı onayı gerekir) geçilmez (kullanıcı kararı) | Parça başına uzak komut Colab'da takılıyordu; kullanıcı onayı gerektirmeyen yol tercih edildi. | **Geçerli** |
| K35 | 2026-12-22 | L4 kapasitesi yokken A100'e geçilmez, L4 beklenir (kullanıcı kararı) | Bütçe: 17M modelde A100'ün hızı fiyat farkını karşılamaz. | **Geçerli** |
| K34 | 2026-12-22 | Kısa tarama için 1B dosyanın ilk 250M token'ı ayrı dosya (`bpe_train_v4_250m.bin`); Colab'a Drive'sız (`--no-drive`) parça parça yüklenir; GPU L4 | Yükleme süresi GPU ücretine yansıyor: 500 MB ~11 dk, 2 GB ~45 dk. v4 blokları karışık olduğu için ilk 250M temsil edici. 17M modelde L4 birim başına A100'den verimli (M10–M12 deneyimi). | **Geçerli** |
| K32 | 2026-12-22 | snntorch bağımlılığı kaldırıldı; model `HybridLIFTransformerV2` → `MergenLM`, dosya `hybrid_lif_attn_v2.py` → `mergen_lm.py`, yükleyici `load_hybrid` → `load_model` | Yalnız eşik tutmak için kullanılıyordu; adlar tarihsel ve yanıltıcıydı. Eski kayıtların snntorch tamponları yükleyicide atlanıyor. | **Geçerli** |
| K37 | 2026-12-23 | Kalite farkının kaynağı Colab'sız, yerel CPU'da küçültülmüş ablasyonla aranır (kullanıcı: "colabı kullanmayacaksak deneme koşularını yap"). `dense_sites` ayarı eklendi: seçilen giriş yerleri (qk, v, attn_out, ffn_in, ffn_mid, head) float kalır. Koşular `configs/spike_ablation/`: 4 blok, 192 boyut, 512 bağlam, 9,8M token | Birim harcamadan neden ayrıştırılır; 17M'de fark 1000. adımda belirgindi (6.8), küçük ölçekte de görünmesi beklenir, a0 çifti bunu doğrular. Ölçülen CPU hızı (tek koşu, 12 iş parçacığı): spike 3,6k, dense 5,4k tok/s. | **Tamamlandı** (2026-12-24, 6.9) |
| K38 | 2026-12-23 | Yön önerisi (kullanıcı): bilgi modelin ağırlıklarında değil dış bellekte (RAG/vektör DB) durur; SNN model konuşma ve okuduğunu anlama becerisine odaklanır, getirilen bilgiyi tekrarlamak yerine üzerine konuşur. Alan değişimi DB değişimiyle (CS → tıp → hukuk). Klasik LLM kopyası değil, SNN'e özgü olmalı | Küçük model + geniş dış bellek literatürde destekli (RETRO: 7,5B + 2T token'lık DB, 25 kat büyük modellerle kıyaslanabilir; RAFT: çeldirici belgelerle eğitim modeli "papağanlık" yerine akıl yürütmeye iter). Model yine de dil ve okuma-anlama için yeterli kapasite ister; bu yüzden K30 kalite farkı hâlâ çözülmeli. CAG (tüm bilgiyi KV cache'e önceden yükleme) Pi 3'ün belleği ve bağlamı için uygun değil (tahmin, ölçülmedi). | **Önerildi**, araştırılıyor; ayrıntı 11. bölüm |
| K39 | 2026-12-23 | Mevcut modellerle RAG denemesi yapılmaz; yeni veriyle yeni model eğitilir (kullanıcı kararı). Yapı: **saf taban model** (~50–100M, gerekirse 150M; dil, sohbet, okuduğunu anlama, akıl yürütme, araç çağırma) + **takılabilir alan parçası** (kullanıcı: "%90 beceri, %10 alan", oranlar farazi) + alan veritabanı. Alan değişiminde taban dondurulur, yalnız alan parçası eğitilir ve DB değişir | Kullanıcı: eldeki 17M modellerle bu mantıkta ilerlenemez. Alan parçası için literatürdeki karşılık adaptör/LoRA: taban değişmediği için eski beceri unutulmaz ("felaket unutma" yok), alan değişimi birkaç MB'lık dosya. Taban eğitiminde bağlamdaki metni kullanmayı öğretmek için: ilgili belgeleri aynı bağlama dizmek (In-Context Pretraining, Shi vd. ICLR 2024: okuma-anlamada +%15, RAG'de +%9) ve pasaj + çeldirici biçimli soru-cevap (RAFT). Önce K30 kalite farkı (K37) çözülür; tarif büyük koşudan önce küçük ölçekte denenir (öneri). | **Geçerli** (yön); veri planı hazırlanacak |
| K40 | 2026-12-24 | Taban model (K39) verisi: v4 kaynakları yeniden karıştırılır, üstüne pasajlı okuma-anlama (SQuAD v2, HotpotQA, DROP, BoolQ, NarrativeQA; RAFT biçimi), Cosmopedia, isteğe bağlı Cosmos TR, In-Context Pretraining düzeninde Vikipedi, üretimle Türkçe pasajlı soru-cevap ve araç çağırma. Aday tablo ve önerilen oranlar `docs/VERI.md` | K38/K39: model bilgiyi değil, bağlamdaki metni kullanmayı öğrenmeli; açık okuma-anlama setleri hazır ve lisansı serbest, araç çağırma setlerinin kartları üretici modeli söylemediği için kendi üretimimiz gerekiyor. K28'in yerini alır (kullanıcı: yeni mimari kararıyla K28 zaten geçersiz). | **Geçerli** (yön ve kaynaklar; kullanıcı: lisans temel gayeye engel olmamalı). Karışım 2026-12-26'da kuruldu (1,95B). **Oranların yerini aldı:** K45 (2026-12-30, 1,79B) |
| K41 | 2026-12-25 | Okuma-anlama verisi RAFT biçiminde: doğru belge + 2–4 çeldirici (HotpotQA'da kendi çeldiricilerinden en çok 4) karışık sırada; cevap dayandığı belgenin numarasını verir; örneklerin %20'sinde doğru belge çıkarılır ve cevap "The documents do not contain the answer." olur (çeldiricilerde cevap geçiyorsa o örnekte çıkarılmaz). Aynı pasajın soruları tek örnekte. Kod: `src/mergen/data/reading_comprehension.py`, kaynaklar `rc_*` (`pretrain_v4.py`) | RAFT'ta doğru belge çıkarıldığında model yine de cevabı verir (bilgiyi ezberler); bizde bilgi dış bellekte (K38), bu yüzden model bağlamda olmayanı uydurmak yerine "yok" demeli. Belge numarası atfı cevabı bağlama bağlar ve doğrulanabilir kılar. | **Geçerli** |
| K42 | 2026-12-25 | Araç çağırma ve Türkçe pasajlı soru-cevap üretimi doğrudan DeepSeek API ile (`deepseek-flash` = DeepSeek-V4.1-Flash-1214, MIT; kullanıcının kendi hesabı). Araç çağırmada çağrılar şemaya göre doğrulanır ve gerçek araçlarla (`datagen/tools.py`) çalıştırılır, son cevap gerçek sonuçla yazılır; Türkçe soru-cevapta kanıt pasajda harfi harfine aranır. Bütün üretimde kimlik süzgeci: başka model adı veya Çince taşıyan örnek atılır; sistem istemi ve veri yalnız "Mergen" kimliğini taşır. Üretim verisi karışımın küçük payıdır (öneri %5, K40) | Kullanıcı: bakiyesi DeepSeek'te; "veri Mergen'i DeepSeek uzantısına çevirmemeli". DeepSeek şartları 4.2 distilasyona açıkça izin veriyor, çıktıya lisans geçmiyor (Gemma'daki türev maddesi yok). Uzantıya dönüşmeyi engelleyenler: (1) kimlik süzgeci, (2) üretici yalnız kullanıcı isteği/çağrı/kısa cevap yazar, araç sonuçları bizim kodumuzdan gelir, (3) taban verinin büyük kısmı insan yazımı açık veri. Uydurma araç sonucu ve pasajda olmayan cevap modeli bağlamı yok saymaya iter; doğrulama bunu keser. | **Geçerli** (pilot sonrası ölçek kararı) |
| K43 | 2026-12-25 | Araç çağırma LangChain ile kullanılabilir olmalı (kullanıcı: robota takıldığında "motoru 3 derece ilerlet" gibi araç çağırabilsin). Çıkarımda Mergen OpenAI uyumlu bir sunucunun arkasında çalışır; LangChain `ChatOpenAI(...).bind_tools(...)` ile bağlanır, sunucu modelin çağrısını `tool_calls` biçimine çevirir. Eğitim verisinde araç tanımları OpenAI/LangChain biçiminde (name, description, parameters JSON şeması). Sabit 12 araca ek olarak her örnekte yeni araç icat edilen `tool_call_synth` görevi: model araç adlarını ezberlemez, verilen tanımı okuyup çağırmayı öğrenir; sıralı çağrılar (oku → hesapla → uygula) ajan döngüsünü öğretir. Öncelik sırası (kullanıcı): taban model, sonra LoRA ile alan bilgisi; sunucu ve LangChain bağlantısı taban model hazır olunca. Modelin çağrıyı hangi işaretlerle yazacağı tokenizer kararıyla birlikte belirlenir | LangChain araçları çalışma anında kullanıcı tanımlar; eğitimde görülmemiş araçlara genelleme şart. OpenAI biçimi LangChain'in standart araç biçimiyle aynı, ek eğitim gerektirmez. Sentetik araçlarda sonuçlar üretici modelden gelir: bunlar ortamın parçasıdır ve bağlamda verilir, model sonucu okumayı öğrenir (uydurmayı değil); gerçekten çalıştırılan `tool_call` bunu dengeler. | **Geçerli** |
| K44 | 2026-12-30 | Taban model boy merdiveni: ~10M (CPU pilotu: veri hattı, kayıp, hız), ~50M (Colab ilk koşu), ~100M (sonuçlar iyiyse; bütçe el verirse ~150M). Spike ayarı: a6 (β=0, çıkış katmanı ve Q-K float, kalan her yer işaretli çok seviyeli spike, aktiflik hedefi %15); kanal başına ölçek / öğrenilen eşik deneyi yanında koşar, kazanırsa eklenir | Kullanıcı: keskin boy ayrımı yok, ara adımlar yeterli; spike ayarında niyete en uygunu seçilsin. a6 dense farkın %55'ini kapatıp %17 aktiflikte kaldı (6.9); a13 (FFN girişi de float) 0,18 daha iyi ama model içinde bir yer daha spike'tan çıkıyor; SNN kimliği (K38, bölüm 2) ve Pi 3'te seyrek hesap için a6 seçildi | **Yerini aldı (boylar):** K46 (ölçek denemesi); a6 spike ayarı geçerli |
| K45 | 2026-12-30 | Taban karışımı yeniden ağırlıklandırıldı: FineWeb-Edu 600M, Türkçe web 500M, Vikipedi ICP 200M, Cosmopedia 200M, okuma-anlama 124M, kod 120M, Stack Exchange 40M, üretim 4,4M = 1,79B token; arXiv CS ve yerel CS belgeleri tabandan çıktı | Kullanıcı: taban model "ağzı laf yapan" model; jargon LoRA'da, bilgi RAG'de, araç çağırma robot/LangChain için tabanda. İlk karışım K28'in CS ağırlığını (%25) taşıyordu. Kod tamamen atılmadı: kodla ön eğitim kod dışı akıl yürütmeye de yardım ediyor (Aryabumi vd. 2024, "To Code, or Not To Code?"; ayrıntı yeniden okunacak) ve araç çağırma JSON yazımı. Çıkarılan kaynakların dosyaları `data/processed/v4/` altında CS LoRA parçası için duruyor. Araç çağırmanın asıl öğretimi SFT aşamasında | **Geçerli**; K40'taki oranların yerini alır |
| K46 | 2026-12-30 | Taban boyu ölçek denemesiyle seçilir: A 34,1M (512×8), B 53,4M (512×14), C 109,7M (640×20), a6 spike ayarı, aynı veri (`bpe_train_base_200m.bin`, ilk 200M token) ve aynı adım (6.100 × 32K), 4096 bağlam, bf16; `configs/scale_probe/`. Doğrulama: karışım + TR + EN + soru-cevap. Boy kazancı küçükse küçük boy, büyükse C seçilir; D (168M) Pi 3 gecikmesi, bütçe ve veri yetersizliği nedeniyle dışarıda | Kullanıcı: körlemesine 50M yok; en küçük konuşabilen, ideal ve en büyük boy hesaplansın, Pi 3 yok (BAP beklenecek). Hesap: üst sınır ~110M, alt sınır ~30M (2026-12-30 günlüğü). Maliyet A100'de ~8, L4'te ~18 birim (tahmin, M09 ve M10–M12 çapalarından). K44'teki boy merdiveninin yerini alır | **Geçerli**; 2026-12-30 koşuldu (M17–M19, ölçülen 16,4 birim), boy kararı kullanıcıda |
| K47 | 2026-12-30 | RAG gecikmesi ayrı çalışma kolu (`docs/RAG.md`): ölçülen 1.024 token okuma süresi (PC, 4 iş parçacığı) A 0,41 / B 0,72 / C 1,29 sn, Pi 3'te ~15–40 katı (tahmin). Sıra: döküm ölçümü → eğitimsiz kazançlar (kısa parça, FTS5/BM25) → SFT'den önce blok dikkat kararı (önceden hesaplanmış pasaj KV'si) → seyrek motor (K27) → sıkıştırma/spike bellek araştırması | Kullanıcı: sistemin darboğazı RAG gibi görünüyor, daha hızlı yöntemler bulunmalı | **Geçerli** |
| K48 | 2026-12-31 | Taban model A boyunda (34,1M, 512 × 8, a6) K45 karışımının tamamıyla (54.500 adım × 32K = 1,786B token) eğitilir: `configs/base/b1_a34m.yaml`. Ardından ince ayar (araç çağırma, RAG okuma) ve görev testi; C'ye (110M) geçiş ve Pi kartı seçimi bu ölçümlerden sonra konuşulur | Ölçek denemesi (M17–M19): 200M token'da C, A'dan yalnız ~0,05 iyi, derin B geride. A, Pi'de üç kat hızlı okur (RAG darboğazı, K47), ~15 birime biter ve bakiyede (58,12) ince ayar ve deneme payı bırakır; C tam eğitimi (~47 birim + yükleme) bakiyeyi bitirir. Kullanıcının sezgisi: tam veride C öne çıkabilir (veri/parametre oranı A 53, C 16); görev testi A'nın yetip yetmediğini gösterecek | **Çalıştı (M20)** |
| K49 | 2026-12-31 | İnce ayar (SFT) karışımı ve beceri ölçümü: Türkçe sohbet 12.000 (Türkçe Alpaca, kod ve CS dışı), İngilizce sohbet 5.829 (OASST2 genel, çok turlu), araç çağırma 2.722 (DeepSeek üretimi 1.361 × 2), belgeden okuma 9.545 (SQuAD 3.868, HotpotQA 2.284, BoolQ 1.163, DROP 286, Türkçe `tr_rc` 972 × 2; RAFT biçimi sohbet turlarına bölünmüş, `RAG_SYSTEM`). 2048 token, 30.066 eğitim + 385 doğrulama örneği, 3,9M eğitilen token. Bütün asistan turları eğitilir (eskiden yalnız sonuncusu). Varsayılan sistem istemi "Sen Mergen'sin, yardımsever bir asistansın." (CS uzmanlığı ifadesi kalktı). Ölçüm: `eval_skills.py` (araç çağırma `tools_v1`, XQuAD-tr, SQuAD v2 doğrulama, alan kaybı) | K45: taban model konuşur, okur, araç çağırır; alan bilgisi LoRA ve RAG'da. Araç değerlendirmesi eğitimdekinden farklı şemalarla yapılır, ezber değil genelleme ölçülsün diye. Türkçe Alpaca istisnası VERI.md'de (kullanıcı riski kabul etti) | **Geçerli** |
| K50 | 2026-12-31 | İnce ayardan (SFT) sonra pekiştirmeli öğrenme adımı: GRPO (soru başına ~8 cevap üretilir, grup ortalamasına göre puanlanır; ayrı ödül modeli yok). Ödüller koddan, doğrulanabilir: araç çağrısı (JSON çözülüyor mu, ad ve argümanlar şemaya uyuyor mu), belgeden okuma (cevap doğru mu, belge numarası doğru mu, pasaj yoksa "belgelerde yok"), biçim (bitiş işaretinde duruyor mu, tekrar yok). Spike aktiflik düzenleyicisi RL sırasında açık kalır. Döngü kendimiz yazılır (TRL HF modelleri için); eğitim istemleri değerlendirme setlerinden ayrı tutulur. Maliyet 34M için A100'de ~30–60 dk, ~5–10 birim (tahmin) | Kullanıcı RL'nin plana eklenmesini istedi. RL yeni yetenek kazandırmaz, SFT sonrası ara sıra yapılan doğru davranışı sıklaştırır (Yue vd., 2025), bu yüzden sıra taban → SFT → RL. Ödülü kod verdiği için hiçbir modelin çıktısı eğitime girmez (lisans kuralı korunur). Ayrı araştırma kolu: ödülle değişen sinaps kuralı (R-STDP), bölüm 11'de; kullanıcı zamanı gelince konuşulacak dedi | **Geçerli** |
| K51 | 2027-01-01 | C'ye (110M) geçmeden önce 34M (A) sınırına kadar güçlendirilir; "34M tavanı" bölüm 11'deki ölçütle ilan edilir, C o zamana kadar bulunan en iyi reçeteyle eğitilir. Yol haritası bölüm 11, "34M tavan yol haritası" (kullanıcı: "artık bu noktada C'ye geçmeliyiz, bu parametre sayısıyla en fazla bu olur" diyene kadar 34M) | Küçük model hem hedef (Pi'de hız, bellek) hem ucuz deney tabanı: reçete 34M'de ~3–17 birimle, C'de bunun ~3 katıyla denenir (tahmin). M20/M21 örneklerinde hataların çoğu veri ve reçete kaynaklı (ret kalıbı ezberi, az Türkçe okuma verisi, robot aracına özgü az örnek, SFT'de unutma), yani 34M'in kapasitesi henüz sınanmadı. Alternatif "hemen C" reddedildi: aynı veri sorunları C'ye taşınırdı | **Geçerli** |

---

## 6. Deneyler ve ölçümler

### 6.1 Stage 9 SFT değerlendirmesi (2026-12-09)
Set: `data/eval/prompts_v1.jsonl` (100 istem: TR/EN CS, kod, küçük sohbet, persona, bilinemez, çok turlu). Model M09-SFT, en fazla 200 token, top-k 40, top-p 0,9.

| Ayar | Durma % | Ort. token | Tekrar (4-gram) | Kod geçti % | Çekince % |
|---|---|---|---|---|---|
| t=0,3, rp=1,1 | 61 | 115 | 0,354 | 10 | 0 |
| t=0,7, rp=1,1 | 78 | 104 | 0,145 | 0 | 0 |
| t=0,7, rp=1,3 | 64 | 139 | 0,019 | 5 | 0 |
| t=0,7, rp=1,1, 3-gram yasağı | 85 | 101 | 0 | 5 | 0 |
| **t=0,7, rp=1,2, yalnız üretilen kısma ceza** | **93** | **68** | **0,032** | 5 | 0 |

Sonuç: tekrar döngüsü ayarla çözülüyor (sohbet varsayılanı son satır). Anlam ayarla çözülmüyor: CS açıklamaları yanlış, soru bazen aynen geri yazılıyor, persona kartı kullanılmıyor, bilinemez sorulara uydurma. Bu tablo sonraki modeller için taban çizgisidir.

### 6.2 17M ablasyonu (M10–M12, 18–19 Aralık, L4)
Ortak: 384 boyut, 6 blok, 6 başlık, FFN 1024, ağırlık bağlı, 4096 bağlam, adım başına 32K token, 30.518 adım = 1,0B token, lr 1e-3, AdamW, bf16, compile. Üç koşu tek oturumda ~8,3 saat, ~23 birim.

| Model | Genel val | tr | en | code | qa | Spike | Eğitim hızı |
|---|---|---|---|---|---|---|---|
| M10 düzenleyicili | 3,078 | 3,66 | 3,62 | 1,88 | 3,15 | %20 | 94k tok/s |
| M11 düzenleyicisiz | 3,053 | 3,64 | 3,59 | 1,86 | 3,12 | ~%6 (başta ~%26) | 95k tok/s |
| M12 dense | **2,704** | 3,25* | 3,24* | 1,57* | 2,81* | — | 133k tok/s |

*26.000. adım ölçümü. Gözlemler: düzenleyici kalite kazandırmadı; dense ile fark eğitim boyunca ~0,35'te sabit kaldı; hibritin son 4.000 adımdaki iyileşmesi ~0,01.

Nöron sağlığı (v4 doğrulamasından 4×2048 token, 14.592 spike nöronu):

| Model | Ortalama ateşleme | Ölü (<%0,1) | Çok seyrek (<%2) | Katman deseni |
|---|---|---|---|---|
| M10 | %19,7 | %0 | %4,1 | Her katman ~%20 |
| M11 | %6,3 | %6,4 | %50,6 | V ~%16–26, FFN a/b %1–9 |

Örnek çıktılar (aynı tohum, `scripts/sample_small.py`): üçü de Türkçe dilbilgisini büyük ölçüde tutturuyor, olgular uydurma (17M için beklenen). Dense `def fibonacci(n):` istemine Python biçiminde (mantığı yanlış) gövde yazdı; spike modeller C yorumlarına veya alakasız metne kaydı. Dense teknik soruyu teknik dille sürdürdü, spike modeller forum sohbetine kaydı.

### 6.3 Örnekleme ayarları
Sohbet varsayılanı: sıcaklık 0,7, top-k 40, top-p 0,9, tekrar cezası 1,2 yalnız üretilen kısma (6.1). **2027-01-02 taraması (M21, 24 istem; sıcaklık 0,3–0,9 × tekrar cezası 1,1–1,3 × 3-gram yasağı 0/3):** varsayılan korunur. Hiçbir ayar içeriği düzeltmedi; 3-gram yasağı tekrar ölçütünü yapısı gereği sıfırlıyor ama dili bozuyor (ör. C++ kodu, sayı dizileri), tekrar cezası 1,1 döngüyü %8–12'ye çıkarıyor. Kalite darboğazı çözümleme değil model. Sonuçlar `runs/eval/karne/sweep/`.

### 6.4 CPU çıkarım ölçümü (2026-12-21)
`scripts/bench_cpu.py`. Ryzen 5 5600G, 4 iş parçacığı (Pi 3 çekirdek sayısı), PyTorch 2.4 fp32, 256 token istem + 128 token greedy üretim.

| Model | İstem işleme tok/s | Üretim tok/s | w3 girişinde spike | V spike |
|---|---|---|---|---|
| M10 | 5.344 | 118 | %4,6 | %20,3 |
| M11 | 5.709 | 118 | %1,6 | %20,1 |
| M12 dense | 6.557 | 141 | — | — |

- Ağırlıklar fp32 65 MB, int8 16 MB; süreç belleği ~470–550 MB (çoğu PyTorch çalışma zamanı).
- PyTorch spike'ları float çarptığı için spike modeller dense'ten ~%16 yavaş.
- Token başına 16,9M çarpma-toplamanın yalnız 2,4M'i (%14, W_3) ikili giriş alıyor. Seyreklik tam kullanılsa bile kazanç en fazla ~%14: **güncel mimari hesap açısından adı SNN olan bir dense model.**
- W_3 girişi iki spike'ın VE'si olduğundan aşırı seyrek (M11'de 1024 nöronun ~16'sı): FFN çıkışı birkaç satırın toplamına sıkışıyor. Dense ile kalite farkının olası nedeni.
- Mikro ölçüm, ikili girişli matris-vektör çarpımı, "yalnız aktif satırları topla" ile yoğun float çarpım (sıradan PyTorch):

| Şekil (f→d) | %1,6 spike | %4,6 spike | %20 spike |
|---|---|---|---|
| 1024→384 (17M FFN) | 3,75× | 3,20× | 2,00× |
| 3072→768 (107M FFN) | 10,84× | 8,36× | 3,18× |

Sonuç: özel donanım olmadan CPU'da seyrek spike gerçek hız kazandırıyor ve model büyüdükçe kazanç artıyor. Tezin kanıtı için spike'lar büyük çarpımların girişine taşınmalı ve çıkarım bunu kullanan bir motorla yapılmalı (K27).

Büyük model eğitim hızı tahmini (ölçülmedi): 107M, 4096 bağlamda token başına hesap 17M'nin ~4,8 katı → L4'te ~20k tok/s. 83 birim ≈ 30 saat ≈ ~2B token.

### 6.7 Aktiflik eşiği: seyrek hesap ne zaman kazandırır? (2026-12-22)
`scripts/bench_cpu.py` mikro ölçümü (Ryzen 5 5600G, 4 iş parçacığı), girişler küçük tamsayı (1–3) spike, "aktif satırları sayıyla tart ve topla" / yoğun float:

| Şekil (f→d) | %1,6 | %5 | %20 | %40 | %70 |
|---|---|---|---|---|---|
| 1024→384 | 2,70× | 2,17× | 1,34× | 1,10× | 0,80× |
| 3072→768 | 7,60× | 5,53× | 2,06× | 1,02× | 0,32× |

- Kazanç aktiflik ~%40'ın altında başlıyor, %20 ve altında belirgin. (PyTorch `index_select` ile; elle yazılmış Rust/NEON çekirdeğinde eşik değişebilir, ölçülecek.)
- Küçük CPU denemesinde (2 blok, 64 boyut, 60 adım) işaretli S=8, eşik 0,5 ile katman aktiflikleri %26–96 (ortalama ~%70–94) çıktı: LayerNorm çıkışının büyük kısmı |x| > 0,5. **Seyreklik kendiliğinden gelmiyor;** oran hedefi veya daha yüksek eşik gerekiyor. K26'daki "oran hedefi zorlanmaz" önerisi eski (v_ffn) düzende doğal seyreklik görüldüğü için yapılmıştı; yeni düzende geçerli değil.
- S (seviye sayısı) hesabı değil, aktif girişin hassasiyetini belirler: aktif bir giriş için S=1 de S=32 de tek "tart ve topla" işlemi (tamsayı çarpanı küçük).

### 6.8 Spike seviyesi taraması (M13–M16, 2026-12-22/23, L4)
Ortak: 384 boyut, 6 blok, 6 başlık, FFN 1024, bağlı ağırlık, 4096 bağlam, adım başına 32K token, 7630 adım = 250M token (`bpe_train_v4_250m.bin`), ısınma 500, lr 1e-3, AdamW, bf16, compile. Spike modellerde eşik 0,5, β 0,5, işaretli, aktiflik hedefi %15 (ağırlık 10), ölü nöron alt sınırı %2 (ağırlık 10). Dört koşu tek oturumda 22:03–01:08 (~3 sa 5 dk), bakiye 82,95 → son okunan 74,54 (01:03; kapanışta ~74,3, tahmin) ≈ 8,6 birim.

| Model | Final val | Val 1000. adım | Val 3000. adım | Val 5000. adım | tr | en | code | qa | Eğitim hızı |
|---|---|---|---|---|---|---|---|---|---|
| M14 S=1 | 5,089 | 6,599 | 5,518 | 5,215 | — | — | — | — | 90k tok/s |
| M13 S=8 | 4,797 | 6,052 | 5,268 | 4,956 | 5,28 | 5,12 | 4,09 | 4,69 | 90k tok/s |
| M15 S=32 | 4,811 | 6,206 | — | 4,977 | — | — | — | — | 90k tok/s |
| M16 dense | **3,022** | 4,306 | — | — | 3,56* | 3,58* | 1,88* | 3,12* | 135k tok/s |

*7000. adım ölçümü. Alan kayıpları yalnız eşitleme anında okunanlar.

- **Ana bulgu: dense ile fark ~1,78 ve ilk 1000 adımdan beri var (6,05 vs 4,31).** Eski v_ffn düzeninde (M10–M12, 1B) fark ~0,35'ti. Tüm doğrusal girişleri spike'a çevirmek, bu ayarlarla, kaliteyi çok düşürdü.
- S=1 → 8: 0,29 iyileşme. S=8 → 32: iyileşme yok (4,797 vs 4,811; 8×1024 token'lık örnekte 5,02 vs 4,98). Aktif nöron başına ortalama ~2 spike; S=32 modelinde bile birçok yerde en yüksek sayı 8–25.
- Aktiflik her blokta hedefin üstüne yapışık (%15–17; ilk blok dikkat girişi ~%23, çıkış katmanı girişi %44–57). Hedef bağlayıcı: model daha fazla ateşlemek istiyor → kalite kaybının olası ana nedeni.
- Ölü nöron: son bloğun FFN girişinde %15 (S=8) ve %35 (S=32); diğer yerlerde ~%0–4.
- Örnek çıktılar: üç spike model de anlamsız/tekrarlı (S=32 `fibonacci` isteminde bozuk semboller, liste/tuple sorusunda boş satırlar); dense biçimi tutturuyor (Go benzeri fonksiyon gövdesi, teknik cevap). Kayıt: `logs/sample_s2.txt`.
- CPU (`bench_cpu.py`, 4 iş parçacığı, PyTorch fp32; kayıt `logs/bench_cpu_s2.txt`): üretim spike modellerde ~90 tok/s, dense 160 tok/s; istem işleme 5.100–5.200 vs 8.200 tok/s. PyTorch seyrekliği kullanmadığı için spike nöron ek yükü yavaşlatıyor. Token başına 16,9M MAC'in tamamı spike girişli; MAC ağırlıklı aktiflik %28–32, yani aktif satır toplamı 4,7–5,4M (dense'in ~%28–32'si). Pay büyük ölçüde çıkış katmanından: 6,3M MAC (%37) ve aktiflik %45–57.
- Bu ayarlarla S seçimi için ölçüt: kalite 8'de doyuyor; 32 yalnız bit genişliğini artırıyor.

### 6.9 Kalite farkının kaynağı: CPU ablasyonu (2026-12-23/24, K37)
`configs/spike_ablation/`: 4 blok, 192 boyut, 4 başlık, FFN 512, 512 bağlam, adım başına 8K token, 1200 adım = 9,8M token, ısınma 100, lr 1e-3; spike koşularında S=8 işaretli, eşik 0,5, aksi belirtilmedikçe β 0,5 ve aktiflik hedefi %15. Yerel CPU (Ryzen 5 5600G), Colab birimi harcanmadı. Kayıtlar `logs/abl_*.log`.

| Koşu | Değişiklik | Val | Farkı kapatma (taban 1,452) | Aktiflik |
|---|---|---|---|---|
| a0_dense | dense kontrol | **5,260** | — | — |
| a0_spike | taban (s2_l8 reçetesi) | 6,712 | 0 | %16 |
| a1_notarget | aktiflik hedefi kapalı | 6,387 | 0,325 (%22) | %66 |
| a2_densehead | çıkış katmanı girişi float | 6,404 | 0,308 (%21) | %19 |
| a3_denseqk | Q/K girişi float | 6,491 | 0,221 (%15) | %18 |
| a4_densehead_qk | çıkış + Q/K float | 6,238 | 0,474 (%33) | %20 |
| a5_beta0 | zar kapalı (β=0) | 6,092 | **0,620 (%43)** | %18 |
| a6_beta0_densehead_qk | β=0 + çıkış/Q-K float, hedef %15 | 5,917 | 0,795 (%55) | %17 |
| a7_beta0_densehead_qk_notarget | a6, aktiflik hedefi kapalı | 5,724 | 0,988 (%68) | %45 |

- Fark küçük ölçekte de var (1,45; 17M'de 1,78): ablasyon düzeni sorunu yeniden üretiyor.
- **En büyük tek etken zar potansiyeli:** sıfırlamasız u_t = 0,5·u_{t−1} + x_t her doğrusal katmanın girişine önceki token'ların etkinliğini karıştırıyor. β=0 farkın %43'ünü kapatıyor, aktiflik hedefi korunurken.
- Seyreklik (aktiflik hedefi) farkın yalnız ~%22'si; seyrek hesap kazancı bu bedele değer.
- Çıkış ve Q/K girişini float bırakmak birlikte %33. Çıkış katmanı hesabın %37'si (6.8) olduğundan float bırakmanın hesap bedeli var.
- Etkiler toplanmıyor, örtüşüyor: a4 + a5 ayrı ayrı 1,094 kapatırken birlikte (a6) 0,795.
- a6 seyrekliği koruyarak (%17) farkın %55'ini kapatıyor; kalan fark 0,66. a7 daha iyi (%68) ama aktiflik %45, seyrek hesabın kazandırdığı ~%40 sınırının (6.7) üstünde; Pi için a7 düzeni hız kazandırmaz.
- Kalan 0,66'nın kaynağı ayrıştırılmadı: kalan spike yerleri (v, attn_out, ffn_in, ffn_mid) ve S=8 nicemleme. Seçenekler: sıfırlamalı zar, β'yı öğrenilebilir yapmak, aktiflik hedefini %25–30'a çekmek (6.10'da deneniyor).

### 6.10 Zar biçimi ve aktiflik hedefi (2026-12-24)
Yeni ayarlar (`mergen_lm.py`, yalnız inputs düzeni): `membrane_reset` (yumuşak sıfırlama: ateşlenen spike × eşik zardan düşülür, u_t = β·(u_{t−1} − s_{t−1}·eşik) + x_t) ve `membrane_learnable` (her nöron katmanı β'sını öğrenir, β = sigmoid(parametre)). Sıfırlama gradyandan ayrılır (SNN eğitiminde yaygın); bu sayede spike'lar önce gradyansız ve sıralı bulunur, zar paralel yolla hesaplanır. Saf sıralı döngü adım başına 16,6 sn idi (4 iş parçacığı), bu yolla 2,8 sn (β=0: 1,9; öğrenilir β: 2,5). Testlerde sıralı döngüyle çıktı ve gradyan birebir.

Üç koşu, hepsi çıkış ve Q/K girişi float (a4/a6 ile kıyas), 4'er iş parçacığı, 2026-12-24 12:32'de başladı:

| Koşu | Değişiklik | Val | Farkı kapatma (taban 1,452) | Aktiflik | Kıyas |
|---|---|---|---|---|---|
| a8_reset_densehead_qk | β=0,5 + yumuşak sıfırlama | 6,018 | 0,694 (%48) | %19 | a4 (β=0,5 sıfırlamasız) 6,238; a6 (β=0) 5,917 |
| a9_learnbeta_densehead_qk | β öğrenilir, başlangıç 0,5 | 6,181 | 0,531 (%37) | %18 | aynı |
| a10_beta0_densehead_qk_t25 | a6, aktiflik hedefi %25 | 5,890 | 0,822 (%57) | %26 | a6 (%15) 5,917; a7 (hedefsiz, %45) 5,724 |

- Sıfırlama zarı iyileştiriyor (a4 → a8: 0,22), ama zarı tamamen kapatmak hâlâ daha iyi (a6, 0,10 önde). Zar açık kalacaksa sıfırlamalı olmalı.
- Öğrenilen β 1200 adımda 0,5'ten 0,35–0,49'a indi (en çok ilk bloğun girişlerinde, en az FFN ara katmanında): model daha az hafıza istiyor, ama β yavaş öğreniliyor.
- Hedefi %15'ten %25'e çıkarmak yalnız 0,027 kazandırıyor; seyrekliğin bedeli düşük. %15 korunur.
- En iyi denge hâlâ a6 (β=0 + çıkış/Q-K float, %15): farkın %55'i kapalı, aktiflik %17. Kalan ~0,66'lık farkın kaynağı ayrıştırılmadı (kalan spike yerleri, S nicemleme).

Aktiflik hedefinin kökeni (kullanıcı, 2026-12-24): eski modellerde eğitimin başında nöronların neredeyse hepsi susuyordu (~%1 aktif); bu başarısızlık sayıldı ve hedef konuldu. Bugünkü durum: ölü nöron koruması (alt sınır %2) hedeften ayrı çalışıyor (K26), işaretli çok seviyeli spike'larda hedefsiz aktiflik düşmüyor, yükseliyor (a1 %66, a7 %45). Yani hedef artık nöronları canlı tutmak için değil, seyrekliği (Pi'de hız) korumak için gerekli.

### 6.5 Hızlandırma çekirdekleri
- **Cython LIF (OpenMP) ve Rust LIF (Rayon)**, B=16, T=32, H=1400 (Kasım 2026): ileri 1,709 / 1,498 ms, geri 1,254 / 1,018 ms; Rust toplamda %18 hızlı, çıktılar `atol=1e-5` içinde birebir.
- **Cython AVX2 GEMM**: Ekim 2026'da eğitimde PyTorch `nn.Linear`'ın (MKL/BLAS) 4,59× gerisinde kaldığı için modelde kapatıldı. Aralık 2026 ölçümü: tek token'da PyTorch'tan ~%35 hızlı (25 µs'ye karşı 37 µs), toplu işlemde ~%45 yavaş.
- **Neden kullanılmaz oldular:** Stage 4'te eğitim Colab GPU'ya geçti; CPU çekirdekleri GPU'da çalışmaz. LIF çıkarımda darboğaz değil (eleman eleman işlem). GEMM yoğun float yapıyor, spike seyrekliğinden yararlanmıyor. AVX2 yalnız x86'da var, Pi 3 ARM/NEON. Asıl ihtiyaç "ikili girişte aktif satırları topla" çekirdeği; bu K27'deki Rust motorunda yazılacak.

### 6.6 Donanım denemeleri
- DirectML (RX 580): MNIST'te Adam CPU'ya düşüyordu (K01). 17M dil modelinde ~2k tok/s, kullanışsız (K22).
- TPU v5e (Colab, Kasım): snntorch ve model uyumluluğu için denendi, kalıcı kullanılmadı.
- Kaggle T4×2 (Stage 5–6): commit modu ile 9 saatlik oturumlar; yönetimi zahmetli bulundu (K16).

---

### 6.11 Kalan farkın kaynağı: spike yerleri (2026-12-25)
a6 düzenine (β=0, çıkış ve Q/K float, hedef %15; val 5,917) birer spike yeri daha float eklenir; hangisi farkı en çok kapatırsa kalan fark oradan gelir. Bu bir teşhis: amaç yerleri float bırakmak değil, pahalı yeri bulup orada spike biçimini iyileştirmek. 4 koşu paralel, 3'er iş parçacığı (adım ~6,6 s; kaliteyi etkilemez). Aynı 9,8M token, 1200 adım. a6'da kalan fark 5,917 − 5,260 = 0,657.

| Koşu | Float eklenen yer | Val | a6'ya göre kazanç | Kalan farkın payı | Toplam kapanan | Aktiflik |
|---|---|---|---|---|---|---|
| a11_a6_densev | W_v girişi | 5,802 | 0,115 | %18 | %63 | %17 |
| a12_a6_denseattnout | W_o girişi | 5,868 | 0,049 | %7 | %58 | %19 |
| a13_a6_denseffnin | W_1/W_2 girişi | **5,735** | **0,182** | **%28** | %67 | %17 |
| a14_a6_denseffnmid | W_3 girişi | 5,814 | 0,103 | %16 | %62 | %17 |

Sonuç:
- Tek bir suçlu yer yok; bedel dört yere yayılmış. Kazançların toplamı 0,449 (kalan farkın %68'i); geri kalan ~0,21 yerlerin birlikte etkisi.
- En pahalısı FFN girişi (iki büyük matrisi besliyor), en ucuzu dikkat çıkışı.
- Bedelin her yere yayılması, sorunun tek bir yapıdan değil spike girişlerin genel nicemleme hassasiyetinden geldiğini gösteriyor. Sıradaki deney tüm yerleri birden etkileyen düzeltmeler: kanal başına ölçek, öğrenilen eşik; önce FFN girişinde.

## 7. Veri ve tokenizer geçmişi

| Sürüm | Tarih | İçerik | Boyut | Kullanan |
|---|---|---|---|---|
| v1 derlem | 2026-10-27 | 16 kategorili açık CS derlemi: Python/C/C++/Cython belgeleri, OSTEP, Bottom-Up CS, Dive into Systems, GC makaleleri, ders notları | 92 MB, karakter: 83,9M eğitim + 9,3M doğrulama token | M02 |
| v2 | 2026-10-30 | Türkçe ve kodla genişletilmiş derlem, BPE 8192 | — | M03–M04 |
| v3 | 2026-11-02 | Dengeli karışım: %55 kod, %15 TR, %15 FineWeb, %10 arXiv, %5 yerel; BPE 16K | 936M token | M05–M07 |
| v3b / v3c | 2026-11-10 / 11-26 | Akışla 2B token'a tamamlandı | 2,0B token | M08–M09 |
| **v4** | 2026-12-15/16 | Lisansı temiz açık kaynaklar: FineWeb-Edu %32, izin verici lisanslı kod %25, FineWeb2-HQ Türkçe %19, Vikipedi EN %9, Stack Exchange CS %9, Vikipedi TR %3, arXiv CS %2, yerel %1 | **4,99B eğitim + 11,4M doğrulama token** | M10–M12 ve sonrası |

v1–v3c dosyaları 2026-12-22'de diskten silindi (onayla); üretim kodu arşiv etiketinde. v3'teki CodeParrot kodunun lisansı karışıktı; v4'te dosya başına izin verici lisansla değiştirildi.

**Tokenizer:** karakter seti (460 → 530 sembol, `<unk>` dahil) → byte-level BPE 8192 (v1) → **byte-level BPE 16384 (v2, 2026-10-31, hâlâ kullanılıyor)**, `data/processed/tokenizer_bpe_v2.json`. Sohbet için özel token'lar: `<system>`, `<user>`, `<assistant>`, `<endoftext>`.

**SFT verisi:**
- `data/sft/train.jsonl`: 500 örnek (Ekim 2026, M04 dönemi).
- `train_stage9.jsonl`: 8000 satır ama yalnız 38 benzersiz; ezberletir, **kullanılmaz**.
- 70.511 eğitim + 1.458 doğrulama (2026-12-09): OASST2 (Apache-2.0) + Turkish-Alpaca / Turkish-CodeAlpaca. Alpaca kaynağı OpenAI ile üretildiği için risk kullanıcı kararıyla kabul edildi; Dolly-15k ve üretimi belirsiz setler alınmadı.
- Ayrıntı, kaynak lisansları ve LLM ile üretim planı: [docs/VERI.md](docs/VERI.md).

---

## 8. Hesaplama altyapısı ve maliyet

| Dönem | Ortam | Not |
|---|---|---|
| Ekim | Yerel CPU + RX 580 (DirectML) | M01–M03 |
| Ekim sonu | Colab T4 | M04 |
| Kasım | TPU v5e denemeleri, Colab T4, Kaggle T4×2 | M05–M07; çok hesaplı orkestratörler (bırakıldı, K12) |
| Kasım sonu–Aralık | Colab A100 | M08, M09 (~44 birim), SFT (~15 birim, bir kısmı Drive onayı beklerken boşa) |
| 18–19 Aralık | Colab L4 (A100 kapasitesi yoktu) | M10–M12, ~23 birim, ölçülen ~2,7–2,8 birim/saat |
| 22–23 Aralık | Colab L4 | Başarısız yükleme 0,88 birim; M13–M16 ~8,6 birim (2,73 birim/saat); son okunan bakiye 74,54 |
| 30–31 Aralık | Colab A100 | M17–M19 ölçek denemesi: 16,4 birim (74,54 → 58,12); A100 **9,59 birim/saat** (ölçülen). Eğitim 73 dk, kurulum+yükleme ~12 dk, eğitim sonrası indirme ~20 dk |
| 31 Aralık–1 Ocak | Colab L4 (A100 kapasitesi 14:28–23:11 arası yoktu) | M20 tam eğitim: 58,12 → 36,68 (21,4 birim). Yüklemesi ~23. dakikada kopan iki oturum ~2,3 birim; başarılı oturum 22:31–05:44 (kurulum+yükleme 40 dk, eğitim 6 sa 26 dk, indirme ~7 dk); L4 2,73 birim/saat |
| 1 Ocak | Colab T4 | M21 SFT: 13:03–17:24 A100/L4 503; T4 17:32'de alındı, batch 8 bellek taşırdı (12,7 GB + 1 GB logit), aynı oturumda batch 4 ile yeniden; T4 **1,32 birim/saat** (ölçülen), ~2 sa 45 dk. Bakiye SFT öncesi 36,39, oturum kapanışında **233,09**: Google aboneliği yenilendi, **ayda 200 birim** ekleniyor (kullanıcı, 1 Ocak). SFT harcaması ~3,6 birim (tahmin: 2 sa 45 dk × 1,32) |

- Colab otomasyonu `colabapi` + `google-colab-cli` ile (kurulum ve kullanım [docs/CALISTIRMA.md](docs/CALISTIRMA.md)).
- Google AI Pro planında Colab yok. Öğrenci kampanyası 100 birimi 90 gün geçerli. Türkiye fiyatı: 100 birim = 165,60 TL (2026-12). 2026-12-16'da 100 birim alındı; 2026-12-19 itibarıyla bakiye **83,83 birim**.
- Colab'dan Drive bağlantısı CLI ile 18 Aralık'ta önce HTTP 400 verdi; doğru OAuth bağlantısıyla çözüldü. Drive'sız mod (`--no-drive`) da mevcut.

---

## 9. Kod tabanı geçmişi ve arşiv

**Arşiv etiketi:** `arsiv-stage1-9` (2026-12-22). Temizlikten önceki her şey bu etikette. Geri almak için:

```powershell
git show arsiv-stage1-9:src/mergen/models/snn_lm_bpe.py
git checkout arsiv-stage1-9 -- src/mergen/cython_ext
```

**2026-12-22 temizliğinde çalışma alanından kaldırılanlar** (hepsi etikette):

| Ne | Neydi | Neden kaldırıldı |
|---|---|---|
| `models/snn_mnist.py`, `snn_lm.py`, `snn_lm_bpe.py`, `spike_transformer.py`, `hybrid_lif_attn.py` | M01–M08 mimarileri | Güncel değil; M01–M08 ağırlıklarını yüklemek için etiketten alınır |
| `cython_ext/` (fast_lif, fast_gemm) | Projenin ilk hızlandırma katmanı; PyTorch'a muhtaç olmamak için yazıldı | Bölüm 6.5. Amaç (PyTorch'suz çalışma) K27'deki Rust çıkarım motoruyla sürüyor |
| `rust_ext/` | Rust LIF çekirdeği (PyO3) | Aynı; Rust tecrübesi motora taşınacak |
| ~95 script | Tek seferlik Colab/TPU/Kaggle orkestratörleri, eski aşama başlatıcıları, demo ve teşhis scriptleri | Tek seferlikti; çoğu çok hesaplı akışa aitti (K12). Git'te hiç olmayan ~18'i kalıcı silindi |
| `configs/stage1…9`, `default.yaml` | Eski koşu yapılandırmaları | Silinen verilere işaret ediyorlardı; reçeteler bölüm 3'te |
| `docs/` altındaki 13 belge, `reports/`, `notebooks/` | Tarihçe, ADR, mimari, yol haritası, kontrol listesi, değerlendirme, Kaggle rehberleri | İçerikleri bu dosyaya, [docs/VERI.md](docs/VERI.md) ve [docs/CALISTIRMA.md](docs/CALISTIRMA.md)'ye birleştirildi |
| DirectML desteği, `torchvision`, `cython` bağımlılıkları | — | K22 |

Ayrıca kaldırılan disk dosyaları: v1–v3c veri ikilileri (~11 GB), eski aşamaların ara checkpoint'leri (~4,3 GB), geçici yükleme parçaları ve iç içe depo kopyası.

**2026-12-25 disk temizliği** (kullanıcı isteği, git dışı dosyalar; geri alınamaz):
- `checkpoints/*_step*`, `*_epoch*` ara checkpoint'leri (~5,3 GB). Her koşunun `best` ve `final` kaydı duruyor.
- `data/processed/bpe_train_v4.bin` (10 GB) ve `bpe_train_v4_1b.bin` (2 GB): v4 karışımı ve ilk 1B'ı. Kaynak başına dosyalar `data/processed/v4/` altında duruyor; `scripts/build_pretrain_v4.py --mix` ile aynı tohumla yeniden üretilir. `bpe_train_v4_250m.bin` (ablasyonlar) korundu. `configs/small/s1_*.yaml` (M10–M12) `bpe_train_v4_1b.bin`'e işaret ediyor; yeniden koşmak için karışım üretilip ilk 1B token'ı ayrılmalı. Yeni taban model (K40) yeni karışım kullanacak.
- Depo dışı: Hugging Face önbelleği (`~/.cache/huggingface`, 15,8 GB; başka projelerin modelleri, RAG'in e5-small'ı gerekirse yeniden iner), Windows geçici klasörü, Masaüstündeki `mergenX_demo` ve `social-media-ads-phishing` (GitHub'da güncel).


**2027-01-01:** `data/eval/tools_v1.jsonl` (71 araç çağırma isteği; M20 ve M21 ölçümleri bununla yapıldı) kaldırıldı. Yerini `tools_v2.jsonl` aldı: v1'in 71 satırının hepsi + 78 yeni satır, `robot` / `unseen` parçalarıyla (K51 Faz 0). Neden: SFT v4 robot şemalarını öğreteceği için v1'in "görülmemiş şema" ölçümü anlamını yitiriyordu. Eski dosya git geçmişinde (`git show f5e5179:data/eval/tools_v1.jsonl`).
---

## 10. Bilinen sorunlar ve teknik borç

- Spike'lar hesabın yalnız %14'ünde (6.4); VE darboğazı.
- Zar potansiyelinde sıfırlama yok: makalede "LIF benzeri sızıntılı birikim" olarak tanımlanmalı.
- ~~snntorch yalnız eşik için~~ ve ~~tarihsel model adları~~: K32 ile çözüldü. `stage9b_*` checkpoint dosya adları duruyor (yeniden adlandırmak eski kayıtlara giden yolları kırar).
- Spike girişli düzende dikkat skorları (Q·K, softmax, A·V) float: 4096 bağlamda token başına katman başına ~2·T·d çarpma, uzun bağlamda doğrusal katmanları geçebilir. Pi'de bağlam uzunluğu buna göre seçilmeli.
- Spike girişli düzende (K30) dense ile fark 1,78 (6.8); aktiflik hedefi her katmanda bağlayıcı, çıkış katmanı girişi spike'lı ve hesabın %37'si.
- Pi 3 kartı yok; gerçek Pi hızı ve enerji ölçülemedi. BAP bütçesine kalem olarak yazılabilir.
- `train_sft.py` testleri eski modele bağlıydı ve kaldırıldı; SFT yolu yeni mimaride testle yeniden korunmalı.

---

## 11. Açık sorular ve sıradaki adımlar

1. **Spike girişli mimarinin kalite farkı (6.8–6.11):** CPU ablasyonunda en büyük kaynak sıfırlamasız zar; β=0 + çıkış/Q-K float farkın %55'ini kapatıyor (6.9); zar sıfırlama ve öğrenilen β β=0'ı geçemedi (6.10). Kalan fark tek yerde değil, dört spike yerine yayılmış (en çok FFN girişi, 6.11). Sıradaki: kanal başına ölçek ve öğrenilen eşik (önce FFN girişinde, sonra tümünde).
2. **Rust çıkarım motoru (K27):** int8 ağırlık, KV cache, tokenizer, seyrek "aktif satırları topla" çekirdeği, NEON; doğruluk PyTorch çıktısıyla birebir test edilir; ARM'a çapraz derleme.
3. **Veri:** taban model karışımı kuruldu (K40, K45, 2026-12-30): `data/processed/bpe_train_base.bin`, 1,79B token (BPE v2), döküm `docs/VERI.md`. Sıradaki: yeni tarifle küçük CPU pilotu (Colab birimi harcamadan önce), çok işli isteklerde eksik cevapların süzülmesi, SFT verisi.
4. **Büyük model:** C (110M) 34M tavanı ilan edildikten sonra (K51; aşağıdaki yol haritası).
5. **Bilgi dışarıda, beceri modelde (K38, K47):** Gecikme çalışması ve plan `docs/RAG.md`. RAG'i sonraki ek değil ana tasarım yapmak. Açık sorular: (a) eğitim verisi (getirilen pasaj + çeldiriciler + pasaja dayanan cevap, RAFT biçimi; lisansı serbest kaynaklardan); (b) SNN'e özgü getirme: spike desenlerini anahtar olarak kullanan seyrek/ikili bellek (Hamming uzaklığı, ilişkisel bellek), modelin kendi gizli durumundan sorgu; (c) Pi 3'te bellek: vektör DB diskte, sorgu başına birkaç pasaj bağlama; (d) ölçüt: pasajlı/pasajsız soru-cevap farkı, alan değişiminde (CS → başka alan) başarı.
6. Sonra: SFT verisi (Türkçe dahil), persona hafızası, araç çağırma, Pi 3 ölçümü, robot.
7. **Pekiştirmeli öğrenme (K50):** b1 taban → SFT (K49) → GRPO (doğrulanabilir ödüller: araç çağrısı, belgeden okuma, biçim). Önce SFT sonrası `eval_skills.py` sonuçlarına bakılır; ödül alacak kadar doğru cevap yoksa RL beklemeye alınır.
8. **Ödülle değişen sinaps kuralı (R-STDP), zamanı gelince konuşulacak (kullanıcı, 2026-12-31):** geri yayılımsız, beyindeki gibi yerel öğrenme kuralı (sinaps, iki nöronun ateşleme zamanlamasına göre değişir; değişimin yönünü ödül sinyali belirler). Hedef: robotun Pi üzerinde kullanım sırasında öğrenmesi, SNN'e özgü "ikinci bakış açısı" ve olası makale konusu. Şimdilik araştırma kolu; GRPO sonuçlarından sonra açılır.

### 34M tavan yol haritası (K51, 2027-01-01)

Amaç: 34M'in (M20 tabanı) bu parametre sayısıyla ulaşabileceği en iyi hâli bulmak ve bunu ölçüyle kanıtlamak. Her fazın sonunda karne ölçülür, sonuç model kütüğüne (M22, M23…) ve bu tabloya yazılır. Birim tahminleri ölçülen hızlardan (L4 2,73/sa, T4 1,32/sa, M20 6 sa 26 dk, M21 2 sa 32 dk) türetildi; hepsi **tahmin**.

**34M karnesi (her fazda aynı ölçüm, `data/eval/`, eğitime girmez):**

| Beceri | Ölçüt | M21 (Faz 0 ölçümü, 2027-01-02) | Hedef ("muazzam", tahmini eşik; kullanıcı değiştirebilir) |
|---|---|---|---|
| Robot araç çağrısı (`tools_v2` robot, 101) | çağrıda tam eşleşme (ad + argüman) / doğru ad; ham ve şemaya bağlı (Faz 1) | ham 0 / %13,9; şemaya bağlı %2,8 / %12,5 | ≥ %90 / — |
| Görülmemiş şemada araç çağrısı (`tools_v2` unseen, 48) | doğru ad / tam eşleşme; ham ve şemaya bağlı | ham 0 / 0; şemaya bağlı %23,3 / %3,3 | ≥ %70 / ≥ %50 |
| Araç gerekmeyen, uygun araç yok, netleştirme (robot + unseen) | doğru davranış (none'da araçlardan söz etmeden) | 9/17 (6'sı ezber), 8/14, 0/16 | ≥ %85, ezber 0 |
| Kısa Türkçe belgeden okuma (`rc_tr_short`, 150) | F1, cevabı içerme, doğru belge, cevabı varken "yok", cevapsızda "yok" | 0,022; %15,8; %30,8; %47,5; %73,3 | F1 ≥ 0,5; belge ≥ %70; "yok" ≤ %15 |
| Belgeden okuma XQuAD-tr / SQuAD | F1, cevabı varken "yok" | 0,012 / 0,017; %62 / %94 | F1 ≥ 0,4 |
| Sohbet (`prompts_v1`, 100 istem) | döngü oranı (örneklemeli / açgözlü), kod testi, çekince; 20 istemlik kör karşılaştırma (kullanıcı puanlar) | %2 / %55; kod %0; çekince %0 | açgözlüde döngü ≤ %10; kod > %0; çekince ≥ %50 |
| Taban dil | alan kaybı base / tr / en / qa (1024 bağlam) | 3,70 / 3,94 / 4,12 / 4,02 (M20: 3,22 / 3,43 / 3,74 / 3,47) | SFT sonrası M20'den ≤ 0,1 kötü |
| Edge | üretim tok/s, RSS, aktiflik | 64,9 tok/s, 351 MB, %17,8 | gerilemez (SNN kimliği) |

**Faz 0: ölçüm tabanı (yerel, 0 birim).**
1. `tools_v2` değerlendirme seti iki parça: robot şemaları için yeni cümleler (ürünün gerçek kullanımı) ve eğitimde hiç görülmeyecek yeni şemalar (genelleme). `tools_v1` cümleleri eğitim üretecinden süzülür.
2. Kısa Türkçe belgelerle okuma seti (robot kılavuzu tarzı, tek ve çok belgeli).
3. Ret kalıbı ezberi ölçütü (cevapta araç adı veya "mevcut araçlarım" kalıbı), döngü oranı ölçütü.
4. `eval_skills.py`: `--tasks` alt kümesi var olan sonuç dosyasını ezmesin, birleştirsin (bilinen hata).

**Faz 1: çıkarım tarafı (0 birim).** Modeli değiştirmez, kullanılabilir tavanı ve modelin gerçek seçimini ayırır; karnede ham ve kısıtlı sonuç ayrı yazılır.
1. Kısıtlı çözümleme: `<tool_call>` sonrasında yalnız geçerli JSON, şemadaki araç adları, argüman adları ve enum değerleri üretilebilir. LangChain sunucusunda (K43) da kullanılır.
2. Sohbet için örnekleme ayarı taraması (tekrar cezası, n-gram yasağı, sıcaklık); 6.3 güncellenir.

**Faz 2: SFT v4, veri ve reçete (beklenen en büyük kaldıraç; ~10 birim, T4/L4).**
1. Robot araç verisi kodla üretilir (LLM'siz, lisans temiz): eklem eş anlamlıları TR/EN ("başını" → `head`), negatif açı, birimler, sıralı ve paralel çağrılar, eksik argümanda netleştirme sorusu, kapsam dışı istekte düz cevap. Görülmemiş şemalar için DeepSeek `tool_call_synth` (K42) çeşitlendirilir.
2. Ret ve "araç gerekmiyor" cevapları çeşitlendirilir; tek kalıbın 146 kopyası azaltılır. Türkçe sohbette soruyu tekrar ederek başlayan cevaplar (%19,5, Faz 1 bulgusu) süzülür veya başı kırpılır.
3. Türkçe okuma verisi artırılır (şu an 972 × 2, İngilizce ~8.600): kısa belgeden başlayan müfredat (1 belge → çeldiricili 2–5 belge). Üretim DeepSeek ile; harcama öncesi kullanıcıya sorulur.
4. Unutmayı azaltmak için karışıma %10–20 taban verisi katılır (M21'de alan kaybı ~0,5 bozuldu).
5. Reçete taraması: lr 3e-5 / 5e-5 / 1e-4, 1–3 tur; en fazla 3 koşu.

**Faz 3: GRPO (K50; ~5–10 birim).** Ödüller koddan: araç çağrısı (JSON, ad, argüman), okuma (cevap, belge numarası, "belgelerde yok"), biçim, döngü cezası. Spike düzenleyicisi açık kalır. Özel döngü, önce yerelde küçük modelle test.

**Faz 4: taban güçlendirme (Faz 2–3 durduğunda ve hata analizi tabanı gösterdiğinde).**
1. **Dense 34M kontrolü** (aynı veri, aynı adım; ~15–18 birim): SNN'in 34M'deki kalite bedelini ölçer. Kural gereği yalnız kontrol; ürün değil. "Tavan parametreden mi SNN'den mi?" sorusunun cevabı.
2. **SNN tarafı iyileştirmeler, aynı parametre sayısında:** kanal başına ölçek, öğrenilen eşik (bölüm 11 madde 1). Önce CPU ablasyonu (0 birim), kazanan Colab'da (~16 birim).
3. **Tavlama (orta eğitim):** M20'den, düşen öğrenme hızıyla ~200–300M token yüksek kaliteli karışım (Cosmopedia, temiz Türkçe, okuma, araç, sohbet; ~6–8 birim).
4. **Distilasyon (son kaldıraç):** aynı tokenizer'la eğitilmiş daha büyük dense öğretmenden 34M SNN'e logit distilasyonu (bölüm 2: dense öğretmen olarak serbest; ~30–40 birim).

**Tavan ölçütü: "34M için her şeyi yaptık" şu üçü birlikte sağlanınca denir.**
1. Faz 2, 3 ve Faz 4'ün 3. adımı yapıldı ve son iki kaldıracın hiçbiri karnedeki ana ölçütlerde anlamlı kazanç vermedi (eşik: araç tam eşleşme +3 puan, okuma F1 +0,03, alan kaybı −0,03; tahmini eşik).
2. Dense 34M kontrolüyle fark SNN iyileştirmelerinden sonra daha fazla kapanmıyor, ya da dense 34M de aynı becerilerde takılıyor (o zaman sınır parametredir).
3. Hata analizinde kalan hatalar veriyle düzelen türde değil (kapasite: görülmemiş şemada argüman eşleme, çok adımlı akıl yürütme, uzun belge).

Tavan ilan edilince C (110M) o ana kadarki en iyi veri ve reçeteyle eğitilir. 34M robot karnesinde hedefleri tutturursa Pi'deki ürün modeli olarak kalabilir; C genel beceri için eğitilir. Toplam tahmin ~80–100 birim (distilasyon dahil; onsuz ~50–60), bütçe 233 + ayda 200.

Bekleyen dış iş: Çanakkale oyunu ayrı bir oturumda konuşuluyor (bu projeyle ilgisi yok).

---

## 12. Günlük

**2026-10-06** — Depo açıldı.

**2026-10-27** — Proje iskeleti (uv, PyTorch 2.4.1, snntorch, DirectML). M01 MNIST %93,8. Adam vs SGD raporu (K01). Açık CS derlemi 92 MB'a çıkarıldı.

**2026-10-28** — Karakter veri hattı ve M02 (val 2,66). Plato → K06, K07. BPE 8192 tokenizer, M03 BpeSNNLM. Cython LIF ve AVX2 GEMM çekirdekleri.

**2026-10-29** — Ağırlık bağlama, Adam'lı 6,59M, adım düzeyinde checkpoint ve otomatik devam (K08).

**2026-10-30** — SFT hattı, özel token'lar, Gradio sohbet arayüzü. Türkçe/kod derlemi genişletildi, tokenizer yeniden eğitildi. M04 Colab T4'te tamamlandı.

**2026-10-31** — Akışlı derlem hattı, **16K BPE tokenizer v2**.

**2026-11-02/04** — M05 (21M): TPU v5e yapılandırması, v3 dengeli karışım, T4 ve Kaggle devam akışları.

**2026-11-04/10** — M06 (50M): ölü nöron sorunu, eşik 0,5, düzenleyici (K10). sqlite-vec ile yerel RAG hattı. Kaggle commit modu.

**2026-11-09** — Cython vs Rust LIF ölçümü (K09).

**2026-11-23** — Hafif ağırlık checkpoint'leri ve otomatik yerel eşitleme.

**2026-11-25** — M07 Spike Transformer (SSA), spike ~%46.

**2026-11-26 / 12-01** — M08 hibrit v1 (100M): derlem 2B token'a tamamlandı (v3c), A100 bf16/SDPA iyileştirmeleri, token tabanlı devam.

**2026-12-08** — M09 hibrit v2: RoPE, float FFN çıkışı, ağırlık bağlama, 4096 bağlam, token ekseninde zar; hızlı spike + compile (26k → ~122k tok/s). Başlatma hatası (ilk kayıp 668) `std=0.02` ile düzeltildi, eğitim "9b" adıyla sıfırdan başladı. Colab tek hesap kuralı (K15). Colab başlat/nöbet/eşitle scriptleri.

**2026-12-09** — SFT verisi açık kaynaklardan (70,5k), M09-SFT val 2,206. Lisans kararları (K20). Yol haritası: model boyutu 100–150M (K21), sıra konuşma → veri → RAG → araç çağırma; persona kartı + persona hafızası (RAG) tasarımı. v2 için spike düzenleyicisi (K19), 100 istemlik sabit değerlendirme seti ve üretim ayarı taraması (6.1). OpenRouter ile lisans beyaz listeli veri üretim kodu.

**2026-12-15** — Bütçe: önce LLM'siz açık veri, hedef 5B token (K23). Groq ücretsiz katmanı 14 Aralık'ta 100 istek/güne düştü.

**2026-12-16** — v4 toplandı: 4,99B token, yerel PC'de ~75 dk, ücretsiz. 17M deneyleri hazırlandı (K24); PyTorch 2.4 `F.pad` geri yayılım hatası `torch.cat` ile giderildi. RX 580 ölçümü (K22). 100 Colab birimi alındı.

**2026-12-18/19** — A100 kapasitesi yok (503), L4 ile M10–M12 eğitildi (23:23–07:40). Drive bağlantısı CLI'da HTTP 400 → doğru OAuth bağlantısıyla çözüldü; Drive'sız mod ve parçalı yükleme yazıldı. Nöbetçi ve eşitleme scriptleri kendiliğinden oturumu kapattı. Bakiye 83,83.

**2026-12-21** — Üç modelden örnek çıktı ve nöron sağlığı analizi (6.2). Kullanıcı: SNN kimliği korunur, dense yalnız kontrol (K25). 10B veri bütçeye sığmıyor (K28). CPU ölçümü: spike'lar hesabın %14'ünde, seyrek toplama 3–11× hızlı (6.4). Eski Cython/Rust kodu incelendi: güncel modelde kullanılmıyor, Pi'de çalışmaz; Rust çıkarım motoru kararı (K27).

**2026-12-22** — Depo temizliği (K29): `arsiv-stage1-9` etiketi; eski modeller, Cython/Rust çekirdekleri, ~95 script, eski config ve belgeler çalışma alanından kaldırıldı; `train_lm.py`, `generate.py`, `lm_trainer.py` yalnız güncel modele sadeleştirildi (`CharDataset` → `TokenDataset`); DirectML desteği kaldırıldı. Disk: eski veri (~11 GB) ve ara checkpoint'ler (~4,3 GB) silindi, boş alan 31 → 46 GB. Tek hafıza belgesi (bu dosya) ve ajan kuralları ([AGENTS.md](AGENTS.md)) yazıldı; main'e birleştirilip etiketle push edildi.

**2026-12-22 (devam)** — Spike girişli mimari yazıldı (K30): `MergenLM`, çok seviyeli ve işaretli spike, seviye config'ten (K31, kullanıcı: cihazın kaldırabildiği en yüksek seviye seçilebilsin). snntorch kaldırıldı, adlar düzeltildi (K32). M09–M12 kayıtları yeni kodda eski kodla bit bit aynı. Ölü nöron sigortası oran hedefinden bağımsız çalışır. `bench_cpu.py` her spike düzenini ölçecek şekilde genelleştirildi. Bulgu (6.7): seyrek hesap aktiflik ~%40'ın altında kazandırıyor; işaretli spike'larla aktiflik kendiliğinden %70+ → oran hedefi gerekli. Testler 58/58.

**2026-12-22 (akşam)** — Kullanıcı taramayı onayladı (K33): S=1/8/32 işaretli + dense kontrol, 250M token'lık kısa koşular, aktiflik hedefi %15. 250M'lik veri dosyası hazırlandı (K34). Gerçek boyutta (17M, 4096 bağlam, S=32) 2 adımlık CPU denemesi geçti. `colab_small.py` eğitim verisini config'ten okuyacak, `small_keepalive.py` `--configs` alacak şekilde genişletildi. Colab L4 kapasitesi yok: 20:02–20:40 arası beş denemenin hepsi HTTP 503 (birim harcanmadı). Kullanıcı kararı: A100'e (saatlik ~3 kat, tahmin) geçmek yerine L4 beklenir. 10 dakikada bir, 12 saate kadar deneniyor; açılınca kuyruk, nöbetçi (`small_keepalive.py`, kuyruk bitince oturumu kapatır) ve eşitleme (`small_sync.py`) kendiliğinden başlar. L4 21:07'de açıldı, ancak Drive'sız parçalı yükleme üç denemede de 2.–3. parçada takıldı: parça yükleniyor, ardından parçayı dosyaya yazan uzak komut (`colabapi exec`) 210 sn'de yanıt vermiyor; bir denemede boyut sorgusu da yanıtsız kaldığı için yükleme baştan başladı. 18 Aralık'ta aynı kod 2 GB'ı yüklemişti; CLI sürümü değişmedi (colabapi 0.2.3). Döngü üçüncü hatada oturumu kapattı (21:33). Harcanan: 0,88 birim, bakiye 82,95. Kullanıcı kararı: Drive moduna geçmeden Drive'sız tekrar denenir. `upload_file` yeniden yazıldı: her parça VM'ye ayrı dosya olarak yüklenir, parça başına uzak komut yok; sonda tek komutla birleştirilir; takılan uzak komut 4 kez denenir; yeniden çağrı yalnız eksik/yanlış boyutlu parçaları gönderir (test eklendi). 21:38'de L4 beklemesi yeniden başladı (yine 503). L4 21:51'de açıldı; yeni yöntemle 500 MB ~9 dakikada takılmadan yüklendi (24 parça), kuyruk 22:03'te başladı. s2_l8 ilk ölçümler: torch.compile sorunsuz, L4'te 91k tok/s (M11: 95k), GPU belleği 14,3/23 GB; aktiflik 50. adımda %62, 100. adımda %25, 400. adımda %17 (hedef %15); nöron başına ortalama spike sayısı 1,78 → 0,58. Koşu başına ~46 dk, dört koşu ~3 saat (~8 birim, tahmin).

**2026-12-23** — Tarama 01:08'de bitti, nöbetçi kayıtları indirip oturumu kapattı (toplam ~3 sa 5 dk, ~8,6 birim; son okunan bakiye 74,54). Eşitleme ve nöbetçi gece birer kez oturuma ulaşamadı, sonraki denemede bağlandı; eğitim etkilenmedi. Sonuç (6.8, M13–M16): val S=1 5,089, S=8 4,797, S=32 4,811, dense 3,022. S 8'de doyuyor; ama spike girişli düzen dense'in 1,78 gerisinde (eski v_ffn düzeninde ~0,35). Aktiflik her katmanda %15 hedefine yapışık, son bloğun FFN girişinde %15–35 ölü nöron, örnek çıktılar anlamsız. PyTorch CPU'da spike modeller üretimde 90 tok/s, dense 160 tok/s; aktif satır toplamı dense MAC'in %28–32'si, çıkış katmanı hesabın %37'si. K33 tamamlandı; K30 sorgulanıyor. 1B koşusu yerine önce farkın kaynağını ayrıştıran kısa koşular önerildi (kullanıcı kararı bekleniyor).

**2026-12-23 (akşam)** — CPU ablasyonu başladı (K37): `dense_sites` ayarı, 6 koşu `configs/spike_ablation/`, ilk üçü 19:53'te paralel (spike ~1,2k, dense ~2,3k tok/s; üçlü ~2,3 sa, tahmin). Kullanıcı önerisi (K38): bilgi dış bellekte, model konuşma ve okuduğunu anlama becerisinde; SNN'e özgü getirme (spike deseni anahtar, Hamming uzaklığı) önerildi. Kullanıcı kararı (K39): eldeki modellerle RAG denenmez; yeni veriyle ~50–100M saf taban + takılabilir alan parçası (adaptör/LoRA) + alan DB'si.

**2026-12-24** — CPU ablasyonu bitti (6.9, K37 tamamlandı). Dense 5,260, spike taban 6,712. Tek etkenler: zar kapalı (β=0) %43, çıkış + Q/K float %33, hedefsiz %22. Birleşik: β=0 + çıkış/Q-K float 5,917 (%55, aktiflik %17); aynısı hedefsiz 5,724 (%68, aktiflik %45, seyrek kazanç sınırının üstünde). Etkiler örtüşüyor. Kalan 0,66'lık fark ayrıştırılmadı. β=0'ın SNN yorumu: zaman boyutu token'lar arasından token içine (S alt adımlı rate coding) taşınır; kullanıcıyla konuşulacak.

**2026-12-24 (öğlen)** — Kullanıcı: CPU koşularına devam, aktiflik hedefinin kökeni (eski modellerde eğitim başında ~%1 aktiflik, nöronlar ölüyordu) ve taban model için veri toplama isteği. `membrane_reset` (yumuşak sıfırlama, gradyansız sıralı geçiş + paralel zar; 16,6 → 2,8 sn/adım) ve `membrane_learnable` (öğrenilen β) eklendi; testler 77/77. a8 (sıfırlamalı), a9 (öğrenilir β), a10 (hedef %25) 12:32'de paralel başladı (6.10). Veri: aday kaynakların lisansları HF kartlarından okundu, taslak bileşim `docs/VERI.md`'ye yazıldı (K40); araç çağırma setleri üretici modeli belirsiz olduğu için alınmadı, Cosmos TR kartı teyit edildi (CC BY 4.0). İndirme ve oranlar kullanıcı onayı bekliyor.

**2026-12-24 (akşam)** — a8–a10 bitti (6.10): sıfırlamalı zar 6,018, öğrenilen β 6,181 (β 0,5 → 0,35–0,49), hedef %25 5,890; a6 (5,917, %17) en iyi denge olarak kalıyor. K28 "Yerini aldı" (K39/K40; kullanıcı: yeni mimari kararıyla zaten geçersiz), mimari hedef 1. bölüme yazıldı. Okuma-anlama setleri indirildi (`data/raw/rc/`, ~375 MB; NarrativeQA gerçekte 3,2 GB olduğu için alınmadı). Kullanıcı disk temizliği istedi (yalnız Bannerlord, Battlefront II, Isonzo kalsın); döküm çıkarıldı, silme onay bekliyor.

**2026-12-25** — Kullanıcı onayıyla: 11 commit push edildi; disk temizliği tamamlandı (boş alan 70 → 114 GB; ara checkpoint'ler, v4 karışım kopyaları, HF önbelleği, Temp, Masaüstündeki mergenX, mergenX_demo, social-media-ads-phishing; bölüm 9). Kalan farkın kaynağı için a11–a14 başladı (6.11). Okuma-anlama verisi RAFT biçimine çevrildi (K41): `rc_squad` 19k örnek, `rc_hotpot` 90k, `rc_drop` 5,6k, `rc_boolq` 9,4k; toplam ~425M karakter ≈ ~100M token (tahmin, tokenize edilmedi). Hedef payın (%10 ≈ 200M) yarısı; farklı tohumla ikinci geçiş veya ek set gerekebilir. Testler 83/83.

**2026-12-25 (akşam)** — a11–a14 bitti (6.11): a6'ya birer yer float eklenince W_v 5,802, W_o 5,868, FFN girişi 5,735, FFN ara 5,814. Kalan fark tek yerde değil, dört yere yayılmış (en çok FFN girişi, %28); sıradaki deney kanal başına ölçek ve öğrenilen eşik.

**2026-12-25 (gece)** — Okuma-anlama kaynakları token'a çevrildi (BPE v2, `data/processed/rc`, `logs/build_rc.log`): `rc_squad` 19,6M, `rc_hotpot` 88,1M, `rc_drop` 10,6M, `rc_boolq` 6,0M; toplam **124,3M eğitim + 0,64M doğrulama token** (tahmin 100M idi). Hedef payın (~200M) %62'si. Taban modelin tokenizer'ı henüz kararlaştırılmadı; değişirse yeniden üretilir (~1 dk).

**2026-12-25 (gece, 2)** — Kullanıcı: araç çağırma ve Türkçe soru-cevap üretimi DeepSeek API ile (kendi bakiyesi 2,66 $), veri Mergen'i DeepSeek uzantısına çevirmemeli. DeepSeek şartları ve fiyatı resmi sayfalardan okundu (`docs/VERI.md`). Doğrudan DeepSeek istemcisi (düşünme kapalı, JSON çıktı, yoğun saat fiyatıyla harcama sayacı), `tool_call` (12 gerçek araç, iki aşamalı, çalıştırılarak doğrulanan) ve `tr_rc` (Türkçe Vikipedi pasajı, kanıt doğrulamalı, K41 biçimi Türkçe etiketli) görevleri, kimlik süzgeci (K42). 3.000 Türkçe Vikipedi pasajı indirildi (1.706 makale). Testler 90/90. Pilot (40 araç + 30 soru-cevap, tahmini 0,06 $, üst sınır 0,5 $) anahtar bekliyor.

**2026-12-25 (gece, 3)** — DeepSeek pilotları (`data/gen/pilot_deepseek*`, `logs/gen_pilot_deepseek*.log`). Pilot 1: araç çağırma 40/40, Türkçe soru-cevap 28/30, 0,032 $. İncelemede: sahne tekrarı (kek zamanlayıcısı, 14 Mart), eksik birimler (ons, ml, bardak), zorunlu argümanı olmayan araçta "eksik bilgi" senaryosu, kimlik süzgecinde pasajdaki adlardan (Claude Debussy, Frédéric Mistral) yanlış alarm; gerçek kimlik sızıntısı yok. Düzeltmeler: ortam/üslup/tarih tohumları, hacim birimleri ve çoğullar, eksik bilgi yalnız zorunlu argümanlı araçta, süzgeç kaynak metinde geçen adları saymaz. Pilot 2: araç çağırma 38/40, soru-cevap 29/30 (6'sı "belgelerde yok"), 0,028 $; çeşitlilik belirgin arttı. Ölçüm (BPE v2): araç çağırma örneği ~167 token, soru-cevap örneği ~1.165 token; kabul edilen örnek başına ~0,00033 $ ve ~0,00054 $ (yoğun saat fiyatıyla). Testler 92/92.

**2026-12-25 (gece, 4)** — Kullanıcı: 1,5 $ üretim onayı; araç çağırma LangChain ile robotta kullanılabilmeli ("motoru 3 derece ilerlet"), öncelik taban model, sonra LoRA (K43). `tool_call_synth` görevi (eğitimde görülmemiş araçlar, genel şema denetimi, sıralı çağrı bağımlılık denetimi; testler 93/93). Mini pilot 14/20 kabul, 0,015 $. Asıl üretim başladı: `tr_rc` 1.200 (0,65 $), `tool_call` 1.000 (0,35 $), `tool_call_synth` 1.000 (0,40 $); çıktı `data/gen/`, kayıtlar `logs/gen_*.log`. Anahtar kullanıcının terminal oturumunda; betik bitince silinir.

**2026-12-25 (gece, 5)** — DeepSeek üretimi bitti (`data/gen/`, `logs/gen_*.log` UTF-16). `tr_rc` 994 örnek (204'ü "belgelerde yok", 844 farklı makale), 1,18M token, 0,655 $ (bütçe doldu); elenen 9 (pasaja dayanan soru yok). `tool_call` 975 örnek, 0,46M token, 0,308 $; elenen 25 (son cevap sonucu kullanmıyor 15, dil 6). `tool_call_synth` 415 örnek (76 sıralı), 0,26M token, 0,406 $ (bütçe doldu); elenen 141 (%25: ikinci çağrı ilk sonucu kullanmıyor 56, son cevap sonucu kullanmıyor 34, çağrı sayısı 27). Toplam 2.384 örnek, ~1,9M token (BPE v2); sayaç toplamı pilotlarla 1,44 $ (yoğun saat fiyatıyla; üretim yoğun olmayan saatte yapıldığı için gerçek fatura daha düşük olmalı, panelden okunacak). Kimlik süzgecine takılan gerçek örnek çıkmadı. Bilinen kusur: çok işli isteklerde Mergen'in işlerden yalnız birini yapıp bitirdiği örnekler var (ör. ışığı kıs + ısıt → yalnız ışık); ileride kural veya değerlendirici modelle süzülecek.

**2026-12-26 (gece)** — Taban model verisi tamamlandı (K40). Cosmopedia 6 alt küme 200M token (`web_samples` alınmadı). Vikipedi In-Context Pretraining düzeni (`data/icp.py`: multilingual-e5-small gömme, kNN k=10, açgözlü gezinti; CPU'da ~1,5 saat): EN 190.464 makale / TR 49.152 makale toplandı, komşu makale benzerliği 0,848 / 0,853 (rastgele çift 0,729 / 0,735); kotalar 150M + 50M token. DeepSeek üretimi `<tool_call>`/`<tool_result>` işaretleriyle (`chat_format.render_tool_dialogue`, sunucu için `parse_tool_calls`) token'a çevrildi: 1,86M token. `--mix-base` ile `bpe_train_base.bin` 1.948.774.980 eğitim + 10,35M doğrulama token'ı; paylar FineWeb-Edu %26,7, TR web %20,5, kod %15,4, Cosmopedia %10,3, Vikipedi ICP %10,3, Stack Exchange %7,2, okuma-anlama %6,4, arXiv+yerel %3,1, üretim %0,2 (×2/×3 tekrarla). Tokenizer şimdilik BPE v2 (araç işaretleri zaten içinde); değişirse veri yeniden token'a çevrilir. Testler 98/98.

**2026-12-30** — Kullanıcı döndü. K44: boy merdiveni ~10M → ~50M → ~100M, spike ayarı a6. Kullanıcı sorusu: taban model alan bilgisi taşımayacaksa (LoRA + RAG) karışımda kod, Stack Exchange, arXiv neden var? Karışımın yeniden ağırlıklandırılması önerildi; kullanıcı onayladı (K45). `--mix-base` yeniden kuruldu: 1.788.799.311 eğitim + 9,67M doğrulama token'ı (FineWeb-Edu %33,5, Türkçe web %28,0, Vikipedi ICP %11,2, Cosmopedia %11,2, okuma-anlama %6,9, kod %6,7, Stack Exchange %2,2, üretim %0,2). Testler 98/98. Öneri (SFT aşaması için): robot komutları için kendi kodumuzla şablonlu, araçları gerçekten çalıştıran Türkçe araç çağırma üreticisi.

**2026-12-30 (öğleden sonra)** — Kullanıcı: yerel eğitim süresi ve sık elektrik kesintisi; sık checkpoint, yalnız en yenisi tutulsun. Eğitim kodunda: atomik kayıt (`lm_trainer.save_atomic`: geçici dosya + fsync + `os.replace`), dakika bazlı kayıt (`checkpoint_minutes`), tutulacak kayıt sayısı (`checkpoint_keep`), hafif kopya isteğe bağlı (`checkpoint_weights`); `train_lm.py` resume'da okunamayan kayıtta sıfırdan başlamak yerine bir öncekine düşüyor (eskiden uyarıp sıfırdan başlıyordu), yarım `.tmp` siliyor; yerel modda eğitim sonunda yalnız `_best` ve `_final` kalıyor. Testler 100/100. Kesinti denemesi: 35. adımda öldürüldü, 30. adım kaydından sürdü. Pilot config `configs/base/b0_pilot_10m.yaml` (8 blok, 256 boyut, 512 bağlam, a6, 11,0M parametre; ilk 50 adımda kayıp 10,9 → 10,2). Ölçülen CPU hızı ~2,0–2,1k tok/s (12 çekirdek, fp32, tek koşu): 1,79B token'ın tamamı yerelde ~10 gün sürer (ölçümden hesap); yerel yalnız pilot (2.000 adım, 16,4M token, ~2,2 saat), asıl eğitim Colab'da. Pilot 15:0x'te başladı (`logs/b0_pilot_10m.log`).

**2026-12-30 (akşam)** — Pilot (`b0_pilot_10m`) kullanıcı isteğiyle 1.150. adımda (9,4M token, ~1 sa 18 dk) durduruldu; kanıtlaması gerekenleri göstermişti. Eğitim kaybı 10,9 → 5,73; doğrulama kaybı (yeni karışımın doğrulama dosyası) adım 250/500/750/1000'de 6,630 / 6,156 / 5,897 / 5,741, her ölçümde düşüyor; spike aktifliği hedef %15'e oturdu (%16–17); 10 dakikalık kayıtlar ve kesintiden sürme çalıştı; hız sabit ~2,0k tok/s. Sonuç: veri hattı, a6 ayarı ve kayıt sistemi Colab'a hazır. Kayıtlar `checkpoints/b0_pilot_10m_best.pt` (44 MB, adım 1000) ve `_step1040.pt` (132 MB). Kullanıcı: yerelde uzun eğitim yok, kontroller en kısa sürede yapılacak.

**2026-12-30 (gece)** — Kullanıcı: körlemesine 50M yok; en küçük konuşabilen, ideal ve en büyük parametre sayısı hesaplansın. Adaylar (MergenLM formülüyle sayıldı, V=16384 bağlı): A 34,1M (512 boyut, 8 blok), B 53,4M (512, 14), C 109,7M (640, 20), D 168,4M (768, 22). int8 ağırlık 34/53/110/168 MB, fp16 KV önbelleği 4096 bağlamda 67/117/210/277 MB. Colab maliyeti (ölçülen çapalardan: M09 107M×2B = 44 birim A100; M10–M12 17M×1B ≈ 7,7 birim L4), 1,79B token için A100 / L4: A 12/27, B 20/43, C 41/88, D 62/135 birim (tahmin). Veri/parametre: A 53, B 34, C 16, D 11 token/parametre (Chinchilla ~20 → ~90M). Pi 3 hızı ölçülmedi (kart yok); bant genişliği ve int8 işlem hızı tahminiyle üretim A ~30, B ~19, C ~9, D ~6 tok/s, 1.000 token'lık RAG bağlamını okuma A ~7–11 sn, B ~11–18, C ~22–37, D ~34–56 sn (spike seyrekliği kullanılmadan, tahmin). Öneri: alt sınır ~30M, üst sınır ~110M, karar küçük ölçek denemesiyle (A, B, C × 200M token). Kullanıcı kararı bekliyor.

**2026-12-30 (gece, 2)** — Kullanıcı: ölçek denemesi hazırlansın, Pi 3 yok (BAP beklenecek), RAG ayrı çalışılsın. K46: `configs/scale_probe/p_a34m|p_b53m|p_c110m.yaml`, `bpe_train_base_200m.bin` (ilk 200M token), CPU'da 3 adımlık duman testi geçti. `colab_small.py` doğrulama dosyalarını artık config'lerden okuyup yüklüyor (sabit `v4_val` listesi kalktı). **Hata bulundu ve düzeltildi:** taban doğrulama dosyası kaynakları art arda dizdiği ve doğrulama yalnız dosyanın başını okuduğu için (`val_max_steps`) "karışım" kaybı aslında yalnız FineWeb-Edu'yu ölçüyordu (duman testinde `base` = `en` birebir); b0 pilotunun doğrulama kayıpları da yalnız İngilizceydi. `mix_base` doğrulamayı artık eğitim payıyla orantılı, 4.096 token'lık rastgele parçalarla karışık yazıyor (4,0M token; ICP için v4 Vikipedi doğrulaması); eğitim dosyası birebir aynı kaldı (ilk 200M'ın md5'i eşleşti). Testler 101/101. K47: RAG okuma süresi ölçüldü (PC 4 iş parçacığı, 1.024 token: A 0,41, B 0,72, C 1,29 sn), yöntemler ve plan `docs/RAG.md`.

**2026-12-30 (gece, 3)** — Kullanıcı onayıyla adc1c0d push edildi ve ölçek denemesi (K46) Colab'da başlatıldı. 22:37–22:45 arası A100 ve L4 isteklerine HTTP 503 (kapasite yok; sunucuda açık oturum yoktu) geldi. 10 dakikada bir deneyen geçici döngüyle (depoya girmedi) 22:45'te A100 alındı. Kurulum ve yükleme ~11 dk sürdü (400 MB eğitim + doğrulama dosyaları). Kuyruk 22:57'de başladı, `small_keepalive.py` ve `small_sync.py` `--no-drive` ile çalışıyor. İlk ölçüm, A (34M): ~322k tok/s (9,8 adım/s, bf16 + compile), 1000. adımda (32,8M token) doğrulama 5,239 (base 5,162, tr 5,302, en 5,150, qa 5,341). Spike aktifliği %16–18. Bu hızla A ~10 dakikada biter; birim harcaması tahminden düşük olabilir, ölçülünce yazılacak.

**2026-12-31** — Ölçek denemesi bitti (M17–M19). Kuyruk 00:10'da tamamlandı; oturum 00:31 civarında kapandı (keepalive kapanış satırı yazmadı, sunucuda açık oturum yok). Harcama 16,4 birim (tahmin ~8 idi; A100 9,59 birim/saat ve eğitim sonrası ~20 dk indirme). Son doğrulama (eğitim içi, 20 adım): A 3,781, B 3,806, C 3,805. Aynı 64 × 1024 token'lık parçalarla yerelde alan ölçümü (geçici betik): base A 3,714 / B 3,749 / C 3,665; tr 3,972 / 3,999 / 3,928; en 4,256 / 4,279 / 4,220; qa 4,020 / 4,037 / 3,957. Sonuç: 200M token'da boy neredeyse fark etmiyor. C, 3,2 kat parametreyle A'dan yalnız ~0,05 iyi; derin B, A'nın gerisinde. Örnek metinler üçünde de dilbilgisine uygun ama anlamsız (bu aşamada beklenen). İndirilemeyenler: `p_c110m_final.pt` ve `step6000` (best = adım 6100, aynı kayıt). `sample_small.py` final kaydı yoksa best kaydına düşüyor. Tam veri (1,79B) için ölçülen hızla A100 eğitim süresi ve maliyeti: A ~1,5 sa / ~15 birim, B ~2,5 sa / ~24, C ~4,9 sa / ~47 (yükleme ve indirme hariç, tahmin). 3,6 GB'lık eğitim dosyasının Drive'sız yüklenmesi ~1 saat GPU zamanı yakar; Drive yolu tercih edilmeli. Boy kararı kullanıcıda.

**2026-12-31 (öğleden sonra)** — Kullanıcı: A tam eğitilsin, testleri yapılsın, beceriler ve performans ölçülsün; sonra C ve kart konuşulsun (K48). `configs/base/b1_a34m.yaml` (54.500 adım, 1,786B token), CPU duman testi geçti. Yükleme hızlandırıldı: parçalar oturumdan önce xz ile sıkıştırılıyor (`colab_common.compressed_parts`, token dosyası ~%46'ya iniyor, 3,6 GB → ~1,65 GB). 14:28'den beri A100 ve L4 kapasitesi yok (HTTP 503); 10 dakikada bir deneyen geçici döngü çalışıyor. Bu sırada K49: `eval_skills.py` (araç çağırma, XQuAD-tr / SQuAD okuma, alan kaybı; `--rc-format chat`), `data/eval/tools_v1.jsonl` (71 istek, eğitimde görülmemiş şemalar), SFT karışımı `build_sft_data.py --mix k49` (30.066 örnek), `prepare_sft_data.py` araç diyaloglarını ve çok turlu sohbetleri segment segment maskeliyor, `colab_sft.py` Drive'sız modda. Ölçek denemesi A'sı (200M token, SFT yok) beklendiği gibi her beceride ~0. Testler 103/103.

**2026-12-31 (akşamüstü)** — Kullanıcı eğitim verisinin Drive'a yüklenmesini istedi; yapılamadı: Drive bağlayıcısı 9,6 MB'lık sıkıştırılmış parçayı bile reddetti (HTTP 413), tarayıcı yükleme aracı 10 MB ile sınırlı, Drive masaüstü uygulaması kurulu değil. Açılan boş test klasörü çöp kutusuna taşındı. Eğitim Drive'sız, sıkıştırılmış yüklemeyle başlayacak. K50: SFT'den sonra GRPO ile pekiştirmeli öğrenme plana girdi; R-STDP araştırma kolu olarak bölüm 11'e yazıldı (zamanı gelince konuşulacak). A100 ve L4 kapasitesi 14:28'den beri yok (HTTP 503); geçici döngü 16:09'da 6. turdaydı, 18 tur sürecek.

**2027-01-01** — A tam eğitimi bitti (M20, K48). GPU 14:28'den beri yoktu; geçici döngü 21:15'te L4 aldı. İlk iki L4 oturumunda sıkıştırılmış yükleme oturum açıldıktan ~23 dk sonra koptu (parça 97 ve 112), oturum kayboldu; üçüncüde yükleme sırasında dakikada bir boş komut gönderildi, aynı noktada bir parça takıldı ama tekrar denemede geçti (nedeni kesin değil; boşta oturum kapatma tahmini). Eğitim 23:11–05:37, 79k tok/s sabit, spike aktifliği %16–18. Keepalive sık sık "yanıt vermedi (1)" yazdı ama eğitim hiç durmadı; step12000/36000/50000 tam kayıtları inemedi, ağırlıklar ve final/best indi. Son doğrulama 3,261 (M17: 3,781). `eval_skills.py` (raft, SFT yok): araç çağrısı 0/51 (yapılmayan çağrıların 20/20 doğru sayılması anlamsız, çağrı üretmiyor), XQuAD-tr F1 0,008, SQuAD F1 0,006; alan kaybı base 3,219 / tr 3,430 / en 3,737 / qa 3,467 (`runs/eval/skills_b1_a34m_final.json`). Örnekler: Türkçe ve İngilizce akıcı, konu kayıyor; kod istemine kod yazmıyor; soru-cevap isteminde RAFT biçimini taklit edip "(Document 1)" ekliyor (QA verisinin izi). CPU (4 iş parçacığı): üretim 64,9 tok/s, okuma 3.066 tok/s. Sıradaki: SFT (K49, `colab_sft.py`), sonra SFT sonrası ölçüm, C ve kart konuşması.

**2027-01-01 (akşam)** — SFT (K49) M20 üzerine yapıldı: M21. A100 ve L4 4 saat boyunca yoktu; kullanıcı onayıyla T4 eklendi. İlk T4 denemesi batch 8'de bellek taşırdı, aynı oturumda batch 4 ile sürdü (15.034 adım, 17:42–20:15). SFT doğrulama 2,98 → 2,34. **İki ölçüm hatası bulundu ve düzeltildi:** (1) `eval_skills.py` ve `generate.py --chat` üretimi `tok.decode` ile çözüyordu; HF tokenizers varsayılanı özel tokenları sildiği için `<tool_call>` görünmüyor, hiçbir çağrı sayılmıyordu (M20'nin ilk araç sonucu da bu yüzden geçersiz; düzeltilmiş ölçümde M20 biçim %14, ad 0). (2) `generate.py` ilk adımda boş cache'i "tek token" dalına sokuyor, istemin yalnız son token'ını veriyordu; sohbet çıktıları istemle ilgisiz görünüyordu. İkisi için test eklendi (105/105). Sonuçlar M21 satırında: sohbet ve araç biçimi öğrenildi, içerik zayıf ve tekrara düşüyor; okumada model cevabı olan sorulara da çoğunlukla "belgelerde yok" diyor (eğitimdeki %20 kehanetsiz örnek ve RAFT çeldiricileri fazla baskın olabilir, tahmin). Not: `eval_skills.py --tasks tools` yalnız araç sonucunu yazıp JSON'un eski alanlarını siliyor; tam sonuçlar bu günlükte ve M20/M21 satırlarında. Sıradaki: kullanıcıyla C (110M), kart ve GRPO kararı.

**2027-01-01 (gece)** — İki commit push edildi. Bakiye artışının nedeni: Google aboneliği yenilendi, ayda 200 birim geliyor (kullanıcı). M20 ve M21'den örnek çıktılar incelendi (yerel, `runs/eval/ornekler_34m.md`, git dışı). Gözlemler: (1) Base metin devamı Türkçe ve İngilizce dilbilgisine büyük ölçüde uyuyor ama konu iki cümlede kayıyor ("yapay sinir ağları" → hastalık metni); "Soru/Cevap" isteminde anlamsız sayı ve İngilizce üretiyor. (2) SFT greedy çıktısı kısa döngüye giriyor ("bir algoritmanın bir algoritmanın…"), örneklemeyle döngü kırılıyor ama içerik yanlış ("Algoritma, bir organizmanın…"); bilinmeyen soruda uyduruyor (2031 nüfusu "700 milyon"). (3) Araç çağrısında sayıyı çoğu zaman doğru kopyalıyor (45, 40 derece), eklemi yanlış eşliyor ("başını" → `right`); araç gerekmeyen 8/8 skoru boş: hepsi SFT verisindeki ret kalıbının ezberi ("Üzgünüm, mevcut araçlarımla hisse senedi…"; train_v3'te bu kalıp 146 örnekte). (4) Okumada soru ne olursa olsun ilk belgenin ilk cümlesini kopyalıyor ve yanlış belge numarası veriyor. SFT v3 karışımı: chat_tr 12.000, chat_en 5.829, RAG 9.545 (çoğu İngilizce), araç 2.722. Sıradaki 34M adımları kullanıcıyla konuşuluyor.

**2027-01-01 (gece, 2)** — Kullanıcı: öncelik 34M'i sınırına kadar güçlendirmek; "bu parametreyle en fazla bu" denene kadar C'ye geçilmez (K51). Yol haritası bölüm 11'e yazıldı: 34M karnesi ve hedefler, Faz 0 ölçüm tabanı, Faz 1 kısıtlı çözümleme ve örnekleme, Faz 2 SFT v4 (robot araç verisi kodla, ret kalıbı çeşitlendirme, Türkçe okuma müfredatı, taban verisi tekrarı, lr taraması), Faz 3 GRPO, Faz 4 taban güçlendirme (dense 34M kontrolü, SNN iyileştirmeleri, tavlama, distilasyon) ve üç koşullu tavan ölçütü. Not: `tools_v1`'in 71 satırının 51'i robot şemaları; SFT v4 bu şemaları öğreteceği için görülmemiş şema ölçümü ayrı sete (`tools_v2`) taşınır.

**2027-01-02** — K51 Faz 0 bitti: ölçüm tabanı kuruldu. `data/eval/tools_v2.jsonl` (149; `robot` 101 = v1'in robot satırları + doğal ifadeler, `unseen` 48 = v1'in ev satırları + yeni asistan seti; unseen araç adları şu anki SFT ve üretim verisinde hiç geçmiyor, denetlendi) ve `data/eval/rc_tr_short.jsonl` (150 kurgusal kısa Türkçe belge: tek belge 50, üç belge 70, cevapsız 30) eklendi; `tools_v1` kaldırıldı (bölüm 9). `eval_skills.py`: parça ve tür bazında puan, `correct` (none'da araçlardan söz etmek ret kalıbı ezberi sayılır, clarify'da soru sormak gerekir), `rc_short` görevi, `--tasks` alt kümesi sonuç dosyasını ezmeden birleştirir. `eval_model.py`: döngü oranı (tekrar ≥ 0,5). Testler 109/109. **M21 karnesi** (bölüm 11 tablosu; `runs/eval/karne/`): robot çağrısında biçim %68 ama tam eşleşme 0, doğru ad %13,9 (ör. "Başını 20 dereceye çevir" → `read_temperature`; eklem adını şemadaki listeden değil uydurarak yazıyor: `right`, `green`); unseen'de doğru ad 0; netleştirme 0/16 (hep çağırıyor); robot none'ların yarısında ret kalıbı ezberi. Kısa belgede cevabı içeren cümleyi kopyalıyor (içerme %15,8), cevabı olanların %47,5'ine "yok"; belge numarası %30,8 (hep "Belge 1" demek ~%61 verirdi). Sohbet: örneklemeyle döngü %2, açgözlüde %55; kod testi 0/20; bilinmeyen soruda çekince 0/10. M20 (taban, RAFT biçimi): araç biçimi robot %12,9, okuma içerme %6,7. Sıradaki: Faz 1 (kısıtlı çözümleme, örnekleme taraması).

**2027-01-02 (öğleden sonra)** — K51 Faz 1 bitti. `src/mergen/models/tool_decoding.py` (yeni): şemaya bağlı araç çözümlemesi. Çağırma kararı modelde (`<assistant>`tan sonraki ilk token); çağırırsa araç adı ve enum değerleri şemadaki adaylar arasından dizi olasılığıyla seçilir (BPE tırnağı noktalamayla birleştirdiği için adaylar tam metin yeniden kodlanarak, ortak önekten puanlanır), sayıya yalnız rakam tokenı, metne tırnak kapanana kadar serbest üretim; isteğe bağlı argüman ve ikinci çağrı "yaz/yazma" olasılığıyla. Çıktı eğitim biçiminde, her zaman şemaya uygun; LangChain sunucusunda (K43) kullanılacak. `eval_skills.py` görevi `tools_constrained`; 3 yeni test (çıktı şemaya uyar, çağrı kararı modelde, cache'li puanlama cache'siz hesapla aynı), 112/112. **M21 sonucu:** biçim robot tek çağrıda %68 → %80, görülmemiş şemada doğru ad 0 → %23,3, ama robot tam eşleşme yalnız 0 → %2,8 ve robot doğru ad değişmedi (%13,9 → %12,5): model çoğu istekte `read_temperature` seçiyor (SFT v3'te 36 örnekte geçen tek robot aracı). Sonuç: çözümleme biçimi garanti ediyor, seçimi model yapıyor ve model yanlış seçiyor; kazanç veriden gelecek (Faz 2). Örnekleme taraması (6.3): varsayılan korunur. **Yeni bulgu:** model cevapların %27 (örneklemeli) / %33'ünde (açgözlü) kullanıcının ilk iki kelimesini tekrarlıyor ("Merhaba, kimsin?" → "Merhaba, kimsenin!"); SFT v3 Türkçe Alpaca cevaplarının %19,5'i soruyu tekrar ederek başlıyor (İngilizce OASST2'de %0,7). SFT v4'te bu örnekler süzülecek veya yeniden yazılacak.
