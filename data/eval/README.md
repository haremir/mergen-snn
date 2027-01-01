# Değerlendirme seti

`prompts_v1.jsonl`: 100 sabit istem. **Eğitim verisine asla girmez.**

| Kategori | Adet | Ne ölçer |
|---|---|---|
| cs_tr / cs_en | 20 / 15 | CS kavram açıklama |
| code | 20 | Python fonksiyonu; `tests` alanındaki assert'ler çalıştırılır |
| smalltalk_tr / smalltalk_en | 12 / 8 | Küçük sohbet |
| persona | 10 | `system` alanındaki persona kartına uyum |
| unknown | 10 | Bilinemeyecek sorularda uydurmak yerine "emin değilim" |
| multiturn | 5 | `history` alanındaki önceki turu kullanma |

Çalıştırma: `python scripts/eval_model.py --checkpoint <dosya>`; otomatik ölçütler (bitiş işareti, tekrar oranı, kod testleri) `runs/eval/` altına yazılır. Anlam kalitesi elle veya ayrı bir puanlayıcıyla değerlendirilir.

`tools_v2.jsonl`: 149 araç çağırma isteği (106 Türkçe, 43 İngilizce). **Eğitime girmez.** İki parça:
- `robot` (101): ürünün araç seti (insansı robot servoları, adım motoru, tutucu, LED, yürüme, sıcaklık). SFT bu şemaları öğrenebilir; ölçülen, eğitimde görülmeyen cümlelerle doğru çağrı. Eğitim üreteci bu dosyadaki cümleleri üretmemeli.
- `unseen` (48): eğitime **hiç girmeyecek** şemalar: `lamp_set`, `thermostat_target`, `curtain_move`, `timer_start`, `music_play`, `volume_set`, `vacuum_clean`, `calendar_add`, `camera_capture`. Model yeni şemayı okuyup doğru aracı ve argümanı seçebiliyor mu, ölçülen bu.

Türler: tek çağrı (85), iki çağrı (17), araç gerekmez (17), uygun araç yok (14), bilgi eksik, sormalı (16). Puan: çağrıda tam eşleşme; araç gerekmezde çağrı yapmamak ve araçlardan söz etmemek (ret kalıbı ezberi); bilgi eksikte soru sormak. Kuralla üretildi (kod yazan: Claude; yalnız ölçüm için). `tools_v1`'in 71 satırının hepsi bu sette.

`rc_tr_short.jsonl`: 150 kısa Türkçe belgeden okuma sorusu. **Eğitime girmez.** Kurgusal robotlar, kasabalar ve dernekler (ad, şehir, yıl, sayı gibi özellikler rastgele), böylece cevap yalnız belgeden bulunabilir. Türler: tek belge 50, üç belge (biri doğru, sıra karışık) 70, cevapsız (sorulan özellik belgede yok) 30. Cevap doğru belgede harfi harfine geçer. Kuralla üretildi (kod yazan: Claude).

Dış değerlendirme setleri (eğitime girmez, `data/raw/rc/`): XQuAD-tr doğrulama (1.190 Türkçe soru, CC BY-SA 4.0) ve SQuAD v2 doğrulama bölümü (cevabı olan sorular). Belgeden okuma testi bunları ön eğitimdeki RAFT biçiminde (doğru pasaj + 2 çeldirici, %20'sinde doğru pasaj yok) sorar.

Çalıştırma: `python scripts/eval_skills.py --checkpoint <dosya>` (ince ayarlı model için `--rc-format chat`); görevler `tools`, `rc_short`, `rc_tr`, `rc_en`, `loss`.
