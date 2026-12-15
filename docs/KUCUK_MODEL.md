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
2. Kendi terminalinde: `python scripts/colab_small.py --gpu A100` — Drive onayından sonra Enter. Üç koşu tek oturumda sırayla çalışır (`scripts/run_queue.py`); oturum düşerse aynı komut kaldığı yerden sürdürür.
3. İzleme: `python scripts/colab_keepalive.py --session mergen-small` ve `python scripts/colab_sync.py --session mergen-small`.

## Karar ölçütü
- Alan bazında doğrulama kaybı (özellikle `tr` ve `code`), spike oranı, ölü nöron oranı.
- Hibrit, dense'e yakınsa (fark küçükse) ve düzenleyici kaybı bozmadan oranı canlı tutuyorsa büyük modelde düzenleyicili hibrit kullanılır.
