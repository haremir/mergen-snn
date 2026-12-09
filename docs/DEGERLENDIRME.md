# Değerlendirme sonuçları

Set: `data/eval/prompts_v1.jsonl` (100 istem). Çalıştırıcı: `scripts/eval_model.py`. Ham çıktılar `runs/eval/` altında (git'e girmez).

## 2026-12-09 — Stage 9 SFT, üretim ayarı taraması
Model: `stage9b_hybrid_100m_sft.pt` (107M, SFT val loss 2,206). En fazla 200 token, top-k 40, top-p 0,9, sabit tohum.

| Ayar | Durma % | Ort. token | Tekrar (4-gram) | Kod geçti % | Çekince % |
|---|---|---|---|---|---|
| t=0,3, rp=1,1 | 61 | 115 | 0,354 | 10 | 0 |
| t=0,7, rp=1,1 (eski varsayılan) | 78 | 104 | 0,145 | 0 | 0 |
| t=0,7, rp=1,3 | 64 | 139 | 0,019 | 5 | 0 |
| t=0,7, rp=1,1, 3-gram yasağı | 85 | 101 | 0 | 5 | 0 |
| t=0,7, rp=1,0, 3-gram yasağı | 88 | 82 | 0 | 0 | 0 |
| t=0,5, rp=1,1, 3-gram yasağı | 81 | 92 | 0 | 5 | 10 |
| **t=0,7, rp=1,2, yalnız üretilen kısma ceza** | **93** | **68** | **0,032** | 5 | 0 |
| t=0,9, rp=1,1, 3-gram yasağı | 82 | 93 | 0 | 5 | 0 |

Kod: 20 sorudan en fazla 2'si testleri geçti. Çekince: 10 bilinemez sorudan en fazla 1'inde "emin değilim" türü ifade.

### Sonuç
- **Tekrar döngüsü ayarla çözülüyor.** Düşük sıcaklık (0,3) döngüyü artırıyor. Sohbette tekrar cezasını yalnız üretilen kısma uygulamak (istemdeki kelimeleri cezalandırmamak) en iyi dengeyi verdi; sohbet için varsayılan bu yapıldı. 3-gram yasağı tekrarı sıfırlıyor ama kodda zararlı olabileceği için varsayılan yapılmadı.
- **Anlam sorunu ayarla çözülmüyor.** Hiçbir ayarda CS açıklamaları doğru değil, küçük sohbette soru bazen aynen geri yazılıyor ("Adın ne?" → "Adın ne?"), persona kartı ve önceki tur kullanılmıyor, bilinemez sorulara uydurma cevap veriliyor. Bu modelin ve verinin sınırı; Aşama 2 (veri) ve Aşama 3 (ana eğitim) ile ölçülecek.
- Bu tablo sonraki modeller için **taban çizgisi**dir.
