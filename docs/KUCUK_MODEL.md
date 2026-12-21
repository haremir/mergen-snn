# Aşama 2b: Küçük model deneyleri

Amaç: büyük (100–150M) modele geçmeden reçeteyi ucuza doğrulamak. Üç koşu yalnız tek bir şeyde ayrışır.

| Koşu | Yapılandırma | Fark |
|---|---|---|
| `s1_hybrid_reg` | `configs/small/s1_hybrid_reg.yaml` | Spike + oran düzenleyicisi (hedef %20, ölü nöron cezası) |
| `s1_hybrid` | `configs/small/s1_hybrid.yaml` | Spike, düzenleyici yok |
| `s1_dense` | `configs/small/s1_dense.yaml` | Spike yok (kontrol) |

Ortak: ~16,9M parametre (384 boyut, 6 blok, 6 başlık, FFN 1024, ağırlık paylaşımlı), 4096 bağlam (büyük modelle aynı), adım başına 32K token (8 × 4096), 30.518 adım = **1,0B token** (v4 karışımının ilk 1B token'ı, `bpe_train_v4_1b.bin`, 2 GB), lr 1e-3, bf16, compile.
Doğrulama alan bazında: `tr`, `en`, `code`, `qa` (her biri 1M token, `data/processed/v4_val/`).

## Çalıştırma
1. `data/processed/bpe_train_v4_1b.bin` dosyasını Google Drive'da `Drive'ım/mergen/` klasörüne yükle (bir kez).
2. Kendi terminalinde: `python scripts/colab_small.py --gpu A100` — Drive onayından sonra Enter. Üç koşu tek oturumda sırayla çalışır (`scripts/run_queue.py`); oturum düşerse aynı komut kaldığı yerden sürdürür. A100 yoksa `--gpu L4`; Drive bağlanmazsa `--no-drive`.
3. İzleme: `python scripts/small_keepalive.py` ve `python scripts/small_sync.py` (ayrıntı: [IZLEME_KUCUK.md](IZLEME_KUCUK.md)).

## Sonuçlar (18–19 Aralık 2026, L4)

A100 kapasitesi yoktu; üç koşu tek L4 oturumunda 23:23–07:40 arası çalıştı (~8,3 saat, ~23 birim). Batch 8 × 4096 L4'e sığdı (13,6 / 23 GB).

| Koşu | Genel val | tr | en | code | qa | Spike | Hız |
|---|---|---|---|---|---|---|---|
| `s1_hybrid_reg` | 3,078 | 3,66 | 3,62 | 1,88 | 3,15 | %20 (zorlanan) | 94k tok/s |
| `s1_hybrid` | 3,053 | 3,64 | 3,59 | 1,86 | 3,12 | %11 (kendiliğinden) | 95k tok/s |
| `s1_dense` | **2,704** | 3,25* | 3,24* | 1,57* | 2,81* | — | 133k tok/s |

Genel val: final kayıttaki `val_loss`. Alanlar: 30.000. adım ölçümü (*dense için 26.000. adım; son ölçüm Drive'daki `train.log`'da).

Gözlemler:
- Düzenleyici bu boyutta bir şey kazandırmadı: düzenleyicisiz hibrit biraz daha iyi ve kendiliğinden daha seyrek (%11) ateşlendi.
- Dense ile hibrit arasında ~0,35'lik fark eğitimin başından sonuna korundu (10.000. adımda 3,00'e karşı 3,35). Mevcut hibrit mimarinin kalite bedeli büyük.
- Hibritin iyileşmesi son 4.000 adımda neredeyse durdu (~0,01); dense hâlâ iyileşiyordu.

## CPU çıkarım ölçümü (21 Aralık 2026)

`python scripts/bench_cpu.py` — Ryzen 5 5600G, 4 iş parçacığı (Pi 3'ün çekirdek sayısı), PyTorch 2.4 fp32, 256 token istem + 128 token greedy üretim.

| Koşu | Prefill tok/s | Üretim tok/s | w3 girişi spike | V spike |
|---|---|---|---|---|
| `s1_hybrid_reg` | 5.344 | 118 | %4,6 | %20,3 |
| `s1_hybrid` | 5.709 | 118 | %1,6 | %20,1 |
| `s1_dense` | 6.557 | 141 | — | — |

Ağırlıklar fp32 65 MB, int8 16 MB; süreç belleği ~470–550 MB (çoğu PyTorch çalışma zamanı).

Bulgular:
- PyTorch spike'ları float olarak çarptığı için hibrit şu an dense'ten ~%16 yavaş; seyreklikten hiç yararlanılmıyor.
- Mevcut mimaride ikili giriş alan tek büyük katman FFN'in `w3`'ü: token başına 16,9M MAC'in yalnızca 2,4M'i (%14). wq/wk/wv/wo, w1/w2 ve lm_head float girişli. Seyreklik tam kullanılsa bile kazanç en fazla ~%14.
- `w3` girişi iki spike'ın VE'si (a·b) olduğundan çok seyrek: düzenleyicisizde token başına 1024 nöronun ~16'sı. FFN çıkışı birkaç satırın toplamına sıkışıyor; dense ile aradaki kalite farkının olası nedeni.
- İkili girişte "yalnızca aktif satırları topla", sıradan PyTorch'ta bile yoğun float çarpımdan hızlı: 1024→384'te %1,6 spike'ta 3,8x, %20'de 2,0x; 3072→768'de (büyük model FFN'i) 10,8x ve 3,2x. Özel donanım olmadan CPU'da gerçek kazanç var.
- Sonuç: tezin kanıtı için spike'lar büyük matris çarpımlarının girişine taşınmalı; VE darboğazı yerine çok seviyeli (tamsayı) spike düşünülmeli.

## Karar ölçütü
- Alan bazında doğrulama kaybı (özellikle `tr` ve `code`), spike oranı, ölü nöron oranı.
- Hibrit, dense'e yakınsa (fark küçükse) ve düzenleyici kaybı bozmadan oranı canlı tutuyorsa büyük modelde düzenleyicili hibrit kullanılır.
