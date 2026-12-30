# Ajan kuralları (Claude Code, Antigravity ve diğerleri)

Bu depoda çalışan her yapay zeka aracı bu kurallara uyar. İşe başlamadan önce [HAFIZA.md](HAFIZA.md) okunur: amaç, değişmez kurallar (bölüm 2), modeller, kararlar ve sıradaki adımlar oradadır.

## İletişim
- Kullanıcıyla **Türkçe** yazışılır.
- Varsayım yapılmaz, sorulur. Fiyat, kota ve hız tahminle söylenmez; ölçülür veya kaynağından okunur, tahminse açıkça "tahmin" denir.

## Hafıza
- Her deney, eğitim, ölçüm, mimari karar veya kod tabanında yapısal değişiklikten sonra `HAFIZA.md` güncellenir: ilgili bölüm (model kütüğü, karar kaydı, ölçümler…) ve en alttaki günlük.
- Yeni model kütüğe sıradaki kimlikle (M13, M14…) girer; yeni karar sıradaki numarayla (K30…) girer. Geçersiz kalan karar silinmez, "Yerini aldı" diye işaretlenir ve yerine geçen yazılır.
- Kod veya belge kaldırılmadan önce ne olduğu ve neden kaldırıldığı `HAFIZA.md` bölüm 9'a yazılır. Kaldırılan şey git geçmişinde kalır; gerekirse etiket atılır.
- Eski bir kural veya karar, kullanıcı açıkça değiştirmeden çiğnenmez. Çelişki görülürse kullanıcıya sorulur.

## Depo düzeni
| Yer | Ne durur |
|---|---|
| `HAFIZA.md` | Proje hafızası (tek kaynak) |
| `docs/CALISTIRMA.md` | Komutlar: eğitim, izleme, değerlendirme, ölçüm |
| `docs/VERI.md` | Veri kaynakları, lisanslar, veri üretimi |
| `docs/RAG.md` | RAG darboğazı, ölçümler ve hızlandırma planı |
| `configs/` | Yalnız güncel ve çalışan eğitim yapılandırmaları (`configs/<deney>/<koşu>.yaml`) |
| `src/mergen/` | Kütüphane kodu: `models/`, `data/`, `training/`, `datagen/`, `utils/` |
| `scripts/` | Komut satırı araçları; her biri başında kullanım örnekli docstring taşır |
| `tests/` | `pytest` testleri |
| `data/eval/` | Sabit değerlendirme seti (eğitime asla girmez) |
| `checkpoints/`, `data/processed/`, `logs/`, `runs/` | Yerel, git'e girmez |

## Kod kuralları
- **Tek seferlik script depoya girmez.** Deneme, teşhis ve tek kullanımlık Colab komutları geçici klasörde yazılır. Depoya giren script tekrar kullanılabilir olmalı.
- Aynı işi yapan ikinci script yazılmaz; var olan genişletilir. Yeni bir yol eskisinin yerini alıyorsa eskisi aynı değişiklikte kaldırılır ve hafızaya yazılır.
- Adlandırma: dosya ve fonksiyon adları ne yaptığını söyler (`bench_cpu.py`, `sample_small.py`). `_v2`, `_new`, `_final2`, `test_` önekli (test olmayan) script, aşama numaralı (`stage8_…`) yeni ad kullanılmaz. Koşu adları config'te `training.run_name` ile verilir.
- Değişiklikten sonra testler çalıştırılır: `.venv\Scripts\python.exe -m pytest tests -q`.
- Proje Python'u `.venv\Scripts\python.exe` (Windows). Komutlar depo kökünden çalıştırılır.

## Güvenlik ve hesaplar
- API anahtarı, parola, OAuth kodu, token ve oturum dosyası (`scripts/.google_auth_state.json`, `~/.config/colab-cli/token*.json`, `.env`) depoya girmez; ajan bunları yazmaz veya terminale girmez, kullanıcı kendisi girer. Depo herkese açıktır.
- Colab yalnız tek hesapla kullanılır; çok hesap ve kota atlatma yok. Eğitim sürerken yalnız okuma ve indirme yapılır.
- Colab birimi harcayan iş, veri hazır ve kod yerelde test edilmiş olmadan başlatılmaz.
- Commit yazarı: `git -c user.email=harunemirhan826@gmail.com commit …`. Push ve geri dönüşü zor işlemler (silme, zorla push) kullanıcı onayıyla yapılır.

## Veri ve lisans
- Kapalı modellerin (Claude, GPT, Gemini…) ve Gemma/Llama gibi özel lisanslı modellerin çıktısı eğitim verisine girmez. İzinli modeller kodda beyaz listededir (`src/mergen/datagen/client.py`).
- Yeni veri kaynağı eklenmeden önce lisansı model kartından okunur ve `docs/VERI.md`'ye yazılır.
