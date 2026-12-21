# Mergen-SNN

Spiking Neural Network (SNN) tabanlı, bilgisayar bilimleri alanında uzman, Türkçe ve İngilizce konuşabilen küçük bir dil modeli. Ana çalışma ortamı edge cihazlar: hedef, Raspberry Pi 3 üzerinde sohbet edebilen, kod yazabilen ve araç çağırabilen bir model; ardından basit bir insansı robot.

Ad, Türk mitolojisindeki akıl ve bilgelik tanrısı **Mergen**'den gelir.

## Nereden başlamalı
- [HAFIZA.md](HAFIZA.md): projenin hafızası. Amaç, kurallar, eğitilen tüm modeller (M01–M12), mimari kararlar ve gerekçeleri, ölçümler, sıradaki adımlar.
- [docs/CALISTIRMA.md](docs/CALISTIRMA.md): eğitim, izleme, değerlendirme ve ölçüm komutları.
- [docs/VERI.md](docs/VERI.md): veri kaynakları, lisanslar ve veri üretimi.
- [AGENTS.md](AGENTS.md): depoda çalışan yapay zeka araçlarının uyduğu kurallar.

## Güncel durum (Aralık 2026)
- Model: hibrit SNN Transformer (float Q/K + RoPE, ikili spike V, spiking SwiGLU), 4096 bağlam, 16K BPE.
- 17M ablasyonu tamamlandı: SNN ile dense kontrol arasında ~0,35 kayıp farkı; CPU'da seyrek spike hesabı 3–11 kat hız gösterdi ama güncel mimaride spike'lar hesabın yalnız %14'ünde.
- Sırada: spike'ları büyük çarpımların girişine taşıyan yeni mimari ve Pi için PyTorch'suz Rust çıkarım motoru.

## Kurulum
[`uv`](https://docs.astral.sh/uv/) ve Python 3.11:
```bash
git clone https://github.com/haremir/mergen-snn.git
cd mergen-snn
uv sync
uv run pytest tests -q
```

## Yapı
```
configs/       güncel eğitim yapılandırmaları
src/mergen/    models, data, training, datagen, utils
scripts/       eğitim, Colab, değerlendirme, ölçüm ve veri araçları
tests/         pytest testleri
data/eval/     sabit değerlendirme seti (eğitime girmez)
```
Eski aşamaların kodu (Stage 1–9 modelleri, Cython/Rust LIF çekirdekleri) `arsiv-stage1-9` git etiketindedir.

## Lisans
[MIT](LICENSE)
