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

`tools_v1.jsonl`: 71 araç çağırma isteği (51 Türkçe, 20 İngilizce). **Eğitime girmez.** Araç şemaları eğitim verisindeki araçlardan farklı adlarla yazıldı (insansı robot servoları, adım motoru, tutucu, LED, yürüme, sıcaklık; akıllı ev lamba, termostat, perde): model yeni şemayı okuyup doğru aracı ve argümanı seçebiliyor mu, ölçülen bu. Türler: tek çağrı 42, iki çağrı 9, araç gerekmez 8, uygun araç yok 6, bilgi eksik (sormalı) 6. Kuralla üretildi (kod yazan: Claude; set yalnız ölçüm için, eğitim verisi değil).

Dış değerlendirme setleri (eğitime girmez, `data/raw/rc/`): XQuAD-tr doğrulama (1.190 Türkçe soru, CC BY-SA 4.0) ve SQuAD v2 doğrulama bölümü (cevabı olan sorular). Belgeden okuma testi bunları ön eğitimdeki RAFT biçiminde (doğru pasaj + 2 çeldirici, %20'sinde doğru pasaj yok) sorar.

Çalıştırma: `python scripts/eval_skills.py --checkpoint <dosya>` (ince ayarlı model için `--rc-format chat`).
