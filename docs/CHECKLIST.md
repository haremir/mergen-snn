# Mergen-SNN — Düzeltme Listesi

Son güncelleme: 8 Aralık 2026. Sıra öncelik sırasıdır.

## A. Yeniden eğitimden ÖNCE (bunlar bitmeden Colab açma)

- [x] **A1. v2 başlangıç ağırlığı hatası.** `std=0.02` eklendi; ölçülen ilk loss 9,78 (önce 668). *(Henüz commit edilmedi.)*
- [x] **A2. Başlangıç loss testi.** `tests/test_hybrid_v2.py`.
- [x] **A3. Dengeli doğrulama seti.** TR / EN / kod için sabit setler (`src/mergen/data/val_sets.py`), loss alan bazında loglanıyor.
- [x] **A4. Etkin batch.** batch 4 × accumulation 16 = 64 dizi (`grad_accum_steps`).
- [x] **A5. Kayıt sıklığı.** 1000 adımda bir Drive'a yazılıyor (8 Aralık'ta doğrulandı), son 3 kayıt tutuluyor.
- [x] **A6. Commit + push.** Colab `main` dalını çekiyor.
- [x] **A7. Kısa deneme.** A100: spike sadeleştirme + `torch.compile` ile 26k → ~107k tok/s ortalama. Stage 9 eğitimi 8 Aralık 2026'da sıfırdan başladı.

## B. SFT ve sohbetten önce

- [ ] **B1. SFT verisi.** `data/sft/train_stage9.jsonl` 8000 satır ama yalnızca **38 benzersiz** soru-cevap. Gerçekten farklı birkaç bin örnek + ayrılmış test kümesi.
- [x] **B2. `train_sft.py` Stage 9 desteği.** Küçük veriyle uçtan uca denendi.
- [x] **B3. Sohbet formatı.** Tek kaynak: `src/mergen/data/chat_format.py`.
- [x] **B4. `generate.py`.** Bitiş token'ında duruyor, KV cache var, `repetition_penalty` hatası giderildi.

- [x] **B5. Sohbet arayüzü.** `starlette<1.0` ve gradio şema düzeltmesiyle açılıyor; önceki turları hatırlıyor.

- [x] **B6. Bağlam hafızası** 512 → 4096 token. Kartta bellek/süre ölçümü C5'te.
- [x] **B7. Colab scriptleri** gerçek oturumda çalışıyor (`colab_start`, `colab_keepalive`, `colab_sync`).
- [ ] **B8. Çok turlu SFT verisi.** Model sohbet geçmişini görüyor ama geçmişli örnekle eğitilmedi (B1 ile birlikte).

## C. Araştırma kararları (rapordaki iddiaları belirler)

- [x] **C1. Spiking.** SNN ana model. Zar potansiyeli token'dan token'a taşınıyor (`membrane_beta: 0.5`, sıfırlama yok). Açık: eğitimde `membrane_beta: 0` ile karşılaştır.
- [ ] **C2. Yoğun (dense) kontrol modeli.** Kod ve config hazır (`configs/stage9_dense_100m.yaml`). Açık: eğitilmedi.
- [x] **C3. Spike oranı** hibrit eğitimde loglanıyor (`spk=%`). Oran düzenlemesi (ceza terimi) yok; C1 kararına bağlı.
- [ ] **C4. Sabit değerlendirme seti.** Yol haritasındaki sızıntısız CS testleri (TR/EN soru, kod görevleri). val_loss tek başına kalite ölçüsü değil.
- [ ] **C5. Hız / bellek / enerji ölçümü** gerçek kartta; ölçülmeden avantaj iddia edilmez.

## D. Temizlik

- [x] **D1.** `.google_auth_state.json` ve geçici yükleme parçaları `.gitignore`'a eklendi.
- [ ] **D2.** Takip dışı dosyalar: `.agent/`, `a.pdf`, `data/temp_upload_chunk.*`, iç içe `mergen-snn/` klonu, tek seferlik Colab scriptleri.

## Daha önce yapılanlar (kodda görüldü, eğitimde henüz kanıtlanmadı)

- [x] RoPE, max_seq 512
- [x] FFN çıkışı float (1-bit darboğaz kaldırıldı)
- [x] Weight tying (başlatma hatası A1 ile giderildi)
- [x] `max_new_tokens` 512 ve `repetition_penalty`
