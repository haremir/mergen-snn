# SFT Veri Planı (Stage 9 sonrası)

## Mevcut durum
- `data/sft/train.jsonl`: 500 örnek, 500 benzersiz, ortalama yanıt 84 karakter, tek tur.
- `data/sft/train_stage9.jsonl`: 8000 satır ama **yalnızca 38 benzersiz** (model ezberler). Kullanılmayacak.
- Temel model: val loss 2,527; akıcı ama olgusal bilgisi yok, kodda fonksiyon gövdesi yazmıyor.
- Karar (kullanıcı): açık veri + Claude'la üretim, TR+EN CS odaklı, hedef 20.000+ benzersiz, çok turlu dahil.

## Hedef bileşim (≥20.000 benzersiz)
| Grup | Adet | İçerik |
|---|---|---|
| Kod yazma (TR+EN istem) | 6.000 | Fonksiyon/sınıf yaz, hata düzelt, kodu açıkla; yanıt tam gövdeli |
| CS kavram açıklama | 5.000 | Veri yapıları, algoritmalar, karmaşıklık, işletim sistemi, ağ, SNN/Mergen |
| Çok turlu sohbet | 4.000 | 2–5 tur, önceki turu kullanan takip soruları |
| Genel sohbet / kimlik | 2.000 | Selam, "adın ne", teşekkür, belirsiz istem |
| Kapsam dışı / bilmiyorum | 2.000 | CS dışı (hukuk, tarif, maç) için kibarca yönlendirme; uydurma yerine "emin değilim" |
| Uzun yanıt (300+ token) | 1.000+ | Adım adım anlatım, uzun kod |

## Kurallar
1. Benzersizlik: aynı (soru, yanıt) bir kez; soru metni %90'dan fazla benzer olanlar elenir. `prepare_sft_data.py` zaten uyarı veriyor.
2. Kod örnekleri çalıştırılarak doğrulanır (Python için `exec` + test); çalışmayan elenir.
3. Yanıt uzunluğu çeşitli olur; mevcut veri çok kısa (84–151 karakter), bu yüzden model kısa kesiyor.
4. Sistem istemi sabit değil, birkaç varyant.
5. Eğitim/doğrulama ayrımı: %5 doğrulama, soru bazında ayrılır (sızıntı yok).
6. Değerlendirme için ayrı sabit 100 soruluk küme (checklist C4), eğitime girmez.

## Kaynaklar (lisans kontrolü sonucu, 9 Aralık 2026)
**Claude çıktısıyla eğitim yapılmayacak.** İki belge de yasaklıyor:
- Kullanım Politikası (https://www.anthropic.com/legal/aup, yürürlük 8 Aralık 2026): "Use outputs to train an AI model ... without prior authorization from Anthropic".
- Tüketici Koşulları (https://www.anthropic.com/legal/consumer-terms, Bölüm 3): rakip ürün için "develop or train any artificial intelligence or machine learning algorithms or models" yasak.
- Yazılı Anthropic izni olmadan Claude'un yazdığı soru-cevap, şablon ve kod örnekleri eğitim verisine girmez. Bu, bu oturumda benim yazacağım örnekleri de kapsar.
- Aynı mantıkla GPT vb. modellerle üretilmiş veri setleri (Alpaca, Evol-Instruct, Magicoder ve benzeri) de alınmaz.

**Kullanılabilecekler:**
1. İnsan yazımı açık veri. Doğrulanan: OASST1 (Apache-2.0, gönüllü insan yazımı, çok turlu; Türkçe yalnızca ~454 mesaj, `synthetic` alanı süzülecek). Dolly-15k (CC BY-SA 3.0 olduğu biliniyor) gibi adaylar indirmeden önce kart üzerinden doğrulanacak.
2. Kullanıcının kendi yazdığı örnekler (özellikle Türkçe CS ve Mergen/SNN konuları).
3. Projenin kendi kodu ve dokümanından programla türetilen örnekler (docstring → "bu fonksiyon ne yapar" gibi); kaynak kullanıcıya ait.
4. Lisansı uygun açık kod verisi (docstring-kod çiftleri); depo lisansları tek tek kontrol edilir.
5. Anthropic'ten yazılı izin alınırsa Claude ile üretim yeniden açılır.

**Sonuç:** 20.000+ hedefi, Türkçe tarafında bu kaynaklarla gerçekçi değil; Türkçe örnek sayısı belirgin biçimde daha az olacak. Bileşim tablosu "hedef"tir, kaynaklar belli olunca gerçek sayılarla yeniden yazılacak.
- BAP raporunda veri kaynağı olarak yalnızca lisansı doğrulanmış kaynaklar anılır.

## Türkçe kaynak taraması (9 Aralık 2026, Hugging Face kartları okundu)
Lisans etiketi tek başına yetmiyor; veriyi hangi modelin ürettiğine bakıldı.
- **Alınmadı, LLM üretimi veya LLM veri setinin çevirisi:** TFLai/Turkish-Alpaca, berhaan/Turkish-CodeAlpaca-20k (Alpaca/CodeAlpaca çevirisi), serhatkagans/turkish-chat-sft-v3 ("Synthetic (LLM-generated)"), Uunan/turkish-knowledge-sft ("Entirely synthetic"), tascib/turkish-instruction (Alpaca türevi) ve benzerleri. Üreten modelin koşulları belirsiz.
- **Alınmadı, belirsiz üretim:** avometre/turkish-wikipedia-qa ("otomatik Q&A üretimi", hangi yöntem belirtilmemiş).
- **Alınmadı, değersiz:** GoktugD/turkish-extractive-qa-1.5m (CC0 ama şablonla üretilmiş sahte varlıklar, sohbet için faydasız).
- **Aday:** atasoglu/databricks-dolly-15k-tr (14 MB, Dolly'nin insan yazımı örneklerinin Google çevirisi, CC BY-SA 3.0; paylaşım şartı karara bağlı). Konular genel, CS ağırlıklı değil.
- Türkçe CS/kod talimat verisi için temiz kaynak bulunamadı.

## Aşamalar
1. Lisans ve koşul kontrolü, aday veri listesi (kullanıcı onayı).
2. Üretim/derleme + benzersizlik + kod doğrulama scriptleri (`scripts/build_sft_data.py`, test dahil).
3. Küçük pilot (~1.000): eğitim, 20 istemde elle bakış.
4. Tam veri (20.000+) ile SFT; `train_sft.py` çok turlu maskelemeyi destekliyor mu kontrol edilir, gerekirse eklenir.
5. Değerlendirme: sabit 100 soru, SFT öncesi/sonrası karşılaştırma.

## Bütçe
Colab bakiyesi 23 birim. A100 ~9,6 birim/sa; 20.000 örnek × 3 epoch SFT'nin saatler değil dakikalar süreceği beklenir, ölçülerek doğrulanacak.
