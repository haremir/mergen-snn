# Mergen-SNN Yol Haritası (9 Aralık 2026)

Kararların tarihli kaydı: [HISTORY.md](HISTORY.md). Veri üretimi ve maliyet: [VERI_URETIMI.md](VERI_URETIMI.md).

Hedef: Türkçe + İngilizce konuşan, kod yazan, SNN tabanlı küçük dil modeli → RAG → araç çağırma → Pi 3 → robot.

## Kararlar
| Konu | Karar |
|---|---|
| Model boyutu | 100–150M parametre. 500M Pi 3'e (1 GB RAM) sığmaz ve eğitimi bütçeyi aşar. |
| Bağlam | 4096 kalır (eski Stage 8 notundaki 512 önerisi uygulanmayacak). |
| Hesaplama | Yalnız Colab. Kaggle yok. Gerektikçe kullandıkça öde (pay as you go) bakiye yüklenir. |
| Veri | Elle yazım yok. Eksik veri OpenRouter üzerinden **çıktı lisansı serbest** açık modellerle üretilir. |
| Sıra | 1) düzgün konuşma → 2) veri → 3) RAG → 4) araç çağırma (tool calling). |
| Kapsam | CS odaklı ama keskin çizgi yok: selamlaşma, hal hatır, kısa sohbet yapabilir. CS dışı bilgi sorularında uydurmak yerine "emin değilim" der. |
| Persona | Kullanıcının tanımladığı persona kartına göre konuşur (aşağıda Persona bölümü). |

## Mevcut durum
- Stage 9: 107M, 4096 bağlam, zamansal zarlı SNN, 2B token. Val loss 2,527.
- SFT (70,5k örnek): biçimi öğrendi, ama yanıtlar çoğunlukla tutarsız ve tekrarlı.
- Spike oranı %7 (düzenleyici kapalı). Stage 6'da düzenleyici açıktı (ağırlık 20, hedef %25), oran bu yüzden canlı kalıyordu. Stage 8'de de kapalıydı.

### Eski Stage 8 notuyla karşılaştırma
DeepSeek'in özetlediği belge Stage 8 mimarisini ve Stage 9 için önerdiği düzeltmeleri anlatıyor. Bu düzeltmelerin hepsi Stage 9'da uygulandı, bağlam da 512 yerine 4096 yapıldı:
- RoPE: yapıldı.
- `lif3` kaldırıldı, FFN çıkışı float: yapıldı.
- Weight tying ve 10 blok: yapıldı.
- Doğrulama seti: alan bazında (TR/EN/kod) sabit kümeyle düzeltildi.
- Zar birikimi yoktu: Stage 9'da token ekseninde zar taşınıyor (u_t = 0,5·u_{t-1} + x_t).

Stage 8'deki `lif_o` ve `lif3` çıkışları daha çok spike üretiyordu, ama belgenin kendi tespitiyle bunlar bilgi darboğazıydı; bu yüzden geri getirilmeyecek. Spike oranı bunun yerine düzenleyiciyle korunacak (Aşama 1).

## Neden "düzgün konuşma" önce veri meselesi
107M bir model için 2B token azdır; benzer boyuttaki açık modeller yüzlerce kat fazla token görür. Küçük modellerde tutarlılığı en çok artıran şey verinin **kalitesi ve sadeliğidir** (ders kitabı tarzı açıklamalar, temiz diyaloglar). Bu yüzden 1. ve 2. maddeler iç içe yürür: konuşmayı düzeltmenin yolu veriyi zenginleştirmektir.

## Aşamalar

### Aşama 0 — Bedava, PC'de (hemen)
1. Sabit değerlendirme kümesi: 100 istem (TR/EN/kod/küçük sohbet/persona), her model aynı ayarla puanlanır.
2. Üretim ayarı taraması (sıcaklık, top-p, tekrar cezası): tekrar döngüsünün ne kadarı ayardan, ne kadarı modelden?
3. Spike düzenleyicisini v2 modele bağla (katman başına hedef oran; spike fonksiyonunun vekil türevi sayesinde türevlenebilir). Varsayılan kapalı, config'ten açılır.

### Aşama 1 — Küçük deneyler (Colab, düşük maliyet)
~20–30M modelle, aynı veriyle kısa eğitimler:
- spike düzenleyicisi kapalı / hedef %20,
- dense kontrol (SNN'nin kaliteye maliyeti),
- membrane_beta 0 / 0,5.
Çıktı: büyük eğitimde hangi mimari kullanılacak.

### Aşama 2 — Veri (asıl iş)
- **Ön eğitim verisi:** mevcut 2B token + OpenRouter ile üretilecek Türkçe/İngilizce ders kitabı tarzı CS metinleri ve diyaloglar. Hedef toplam 5–10B token.
- **SFT verisi:** kimlik, CS soru-cevap, kod (çalıştırılarak doğrulanan), çok turlu sohbet, "bilmiyorum"/kapsam dışı örnekleri; daha sonra RAG (bağlamdan cevap) ve araç çağırma örnekleri.
- Önce küçük pilot (~1M token): kalite ve gerçek maliyet ölçülür, bütçeye sen karar verirsin.

**Kullanılabilecek modeller (lisans kontrolü, 9 Aralık 2026):**
| Model | Lisans | Durum |
|---|---|---|
| DeepSeek-R1 | MIT, kart açıkça "distillation for training other LLMs" izni veriyor | Uygun |
| DeepSeek-V3-0324 | MIT | Uygun |
| Qwen3 (32B, 235B-A22B) | Apache-2.0 | Uygun |
| Mistral Small 3.1 | Apache-2.0 | Uygun |
| Gemma | Çıktısıyla eğitilen model "Model Derivative" sayılır, Gemma koşulları bulaşır | Kullanılmaz |
| Llama 3.x, Qwen2.5-72B | Kendi özel lisansları, ek şartlar | Kullanılmaz |
| Claude, GPT, Gemini | Koşullar çıktıyla model eğitimini kısıtlıyor | Kullanılmaz |

OpenRouter çıktı haklarını her modelin kendi koşullarına bırakıyor; sağlayıcı seçerken veri saklamayan (ZDR) sağlayıcılar tercih edilir. API anahtarını kullanıcı kendi ortam değişkenine (`OPENROUTER_API_KEY`) koyar.

### Aşama 2b — Küçük model (10–20M) ile reçete doğrulama
Veri tamamlanınca önce 10–20M parametrelik model eğitilir ve değerlendirme setiyle ölçülür (Aşama 1'deki ablasyonlar burada yapılır). Reçete tutarsa büyük modele geçilir.

### Aşama 3 — Ana eğitim
Kazanan mimariyle 100–150M, 5–10B token. Maliyet Aşama 1'de ölçülen hızla hesaplanıp bakiye ona göre yüklenir.

### Aşama 4 — RAG
CPU'da çalışan küçük gömme modeli + yerel indeks. Belgeler lisansı uygun CS kaynakları. Model, bağlamdan cevap verme örnekleriyle SFT'lenir.

### Persona (Aşama 2'de veri, Aşama 4'te RAG ile)
İki katman:
1. **Persona kartı → sistem istemi.** Ad, kişilik, konuşma üslubu (resmi/samimi, emoji, hitap), ilgi alanları, sınırlar. Kısa ve her zaman bağlamda. Persona değiştirmek = kartı değiştirmek; yeniden eğitim gerekmez.
2. **Persona hafızası → RAG.** Personanın uzun geçmişi, kendine ait bilgiler ve önceki konuşmalardan notlar ayrı bir indekste durur; soruya göre ilgili parçalar bağlama eklenir. Kart üslubu, hafıza içeriği taşır.

Bunun çalışması için SFT verisinde **çok çeşitli persona kartlarıyla** konuşma örnekleri gerekir (aynı soruya farklı personalardan farklı üslupla cevap). Model böylece "kartı oku, ona göre konuş" davranışını öğrenir; tek bir personaya ezber yapmaz. Veri, lisansı uygun açık modellerle üretilir (bkz. Aşama 2).

Gerçekçi beklenti: 100–150M model üslubu (hitap, ton, uzunluk) iyi taşır; uzun sohbette personadan kayma ve personaya ait olguları karıştırma olabilir. Hafıza RAG'i ve değerlendirme setindeki persona testleri bunu ölçer.

Küçük sohbet (small talk) için de ayrı veri: selamlaşma, hal hatır, teşekkür, şaka, vedalaşma; Türkçe ve İngilizce, persona kartlarıyla birlikte. Hazır diyalog veri setleri (ör. PersonaChat, DailyDialog) kullanılmadan önce lisansları tek tek kontrol edilir.

### Aşama 5 — Araç çağırma
Sohbet biçimine araç çağrısı ve sonucu için özel işaretler eklenir; RAG ilk "araç" olur. Ardından int8 ve Pi 3 ölçümleri.

## Bütçe notları
- Mevcut bakiye 7,76 birim. Öğrenci kampanyasındaki 100 birim 90 gün geçerli (kullanıcının bilgisi); aylık yenilenmiyor.
- Colab'ı uzaktan kontrol (`colabapi`) yalnız pozitif ücretli bakiyeyle serbest; bakiye biterse scriptler çalıştırılmamalı.
- Ölçülen: Stage 9 (107M, 2B token, A100) ≈ 44 birim; SFT ≈ 15 birim (bir kısmı Drive onayı beklerken boşa gitti).
