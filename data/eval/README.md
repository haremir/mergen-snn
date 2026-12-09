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
