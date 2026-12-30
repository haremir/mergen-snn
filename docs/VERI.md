# Veri: kaynaklar, lisanslar ve üretim

Veri sürümlerinin geçmişi ve kararların gerekçeleri [HAFIZA.md](../HAFIZA.md) bölüm 5 ve 7'de. Bu belge güncel kaynakları, lisansları ve kullanım komutlarını tutar.

## İlkeler
- Önce LLM'siz açık veri (2026-12-15 kararı, bütçe). LLM ile üretim yalnız açık verinin karşılayamadığı boşluklar için (Türkçe sohbet, persona, küçük sohbet), önce ücretsiz katmanlarla.
- Kapalı modellerin (Claude, GPT, Gemini) ve Gemma/Llama gibi özel lisanslı modellerin çıktısı alınmaz. Aynı ilkeyle kapalı modellerle üretilmiş setler (Evol-Instruct, Magicoder vb.) de alınmaz. İstisna: Turkish-Alpaca / Turkish-CodeAlpaca, kullanıcı kararıyla riski kabul edilerek SFT'de kullanıldı.
- Lisans etiketi tek başına yetmez; verinin hangi yöntemle ve hangi modelle üretildiğine bakılır.
- Ticari olmayan lisanslılar (ör. CC BY-NC-SA) ve lisansı belirsiz birleşik setler alınmaz.
- Değerlendirme seti (`data/eval/`) hiçbir eğitime ve üretime girmez.

## Ön eğitim verisi v4 (5B token)
Toplama: `scripts/build_pretrain_v4.py` (kod: `src/mergen/data/pretrain_v4.py`). Tokenizer 16K BPE v2.

| Kaynak | Kota | Pay | Lisans |
|---|---|---|---|
| FineWeb-Edu `sample-10BT` | 1,60B | %32 | ODC-By 1.0 |
| Kod (codeparrot/github-code-clean, yalnız MIT/Apache-2.0/BSD/ISC…) | 1,25B | %25 | Dosya başına izin verici lisans |
| FineWeb2-HQ Türkçe (`tur_Latn`) | 0,95B | %19 | ODC-By 1.0 |
| Vikipedi EN | 0,45B | %9 | CC BY-SA 4.0 |
| Stack Exchange (CS siteleri, sonra Stack Overflow; puanı ≥2 cevaplar, döküm 2026-06-30) | 0,45B | %9 | CC BY-SA 4.0 |
| Vikipedi TR | 0,15B | %3 | CC BY-SA 4.0 |
| arXiv CS özetleri | 0,10B | %2 | CC0 |
| Yerel CS belgeleri (açık ders kitapları, dil belgeleri) | 0,05B | %1 | CC BY / PSF / MIT-Apache / CC BY-SA |

Sonuç: 4,99B eğitim + 11,4M doğrulama token'ı (arXiv ve yerel belgeler tükendiği için kotanın biraz altında). Türkçe ≈ %22, kod ≈ %25.

Kullanım:
- Kaynak başına toplama, kaldığı yerden devam eder: `--sources fineweb_edu,code`. Çıktı `data/processed/v4/<kaynak>.{train,val}.bin`.
- Belgelerin %0,5'i (kaynak başına en çok 2M token) doğrulamaya ayrılır → alan bazlı ölçüm (`data/processed/v4_val/{tr,en,code,qa}.bin`).
- `--mix`: 65.536 token'lık bloklar sabit tohumla karıştırılır → `data/processed/bpe_train_v4.bin`, `bpe_val_v4.bin`, `v4/manifest.json` (kaynak başına token ve lisans). İlk 1B token `bpe_train_v4_1b.bin` olarak 17M deneylerinde kullanıldı.

Aday ama alınmamış: Cosmos-Turkish-Corpus v1.0 (CC BY 4.0, kart 2026-12-24'te teyit edildi; taban model adayı, aşağıda). Alınmayan: vngrs-web-corpus (CC BY-NC-SA).

Eski v1 derleminin kaynakları (Ekim 2026): Python belgeleri (PSF), GNU C kılavuzu (GNU FDL), cppreference (CC BY-SA 3.0), Cython belgeleri (Apache-2.0), OSTEP, Computer Science from the Bottom Up (GNU FDL), Dive into Systems (CC BY-NC-ND 4.0), Papers We Love GC makaleleri, Unix Time-Sharing System makalesi.

## Taban model verisi (K39, K40)
Hedef: ~50–100M saf taban model (dil, sohbet, okuduğunu anlama, akıl yürütme, araç çağırma); CS bilgisi ağırlıktan çok dış bellekte (K38). Bütçe ~2B token (100M model için ~20 token/parametre; tahmin). Lisanslar 2026-12-24'te HF kartlarından ve API etiketinden okundu; boyutlar HF datasets-server'dan.

### Aday kaynaklar
| Kaynak | Ne verir | Lisans (kart) | Boyut | Durum |
|---|---|---|---|---|
| v4 kaynakları (FineWeb-Edu, kod, FineWeb2-HQ TR, Vikipedi, Stack Exchange, arXiv) | Genel dil, kod, Türkçe | Yukarıdaki tablo | Yerelde `data/processed/v4/` | Elde; yeniden karıştırılır |
| rajpurkar/squad_v2 | Pasajlı soru-cevap, cevapsız sorular dahil ("bilmiyorum" becerisi) | CC BY-SA 4.0 | 18 MB, 142k | **İndirildi** (130k eğitim + 12k doğrulama) |
| hotpotqa/hotpot_qa | Çok adımlı soru-cevap, **çeldirici paragraflı** (RAFT biçimine doğrudan uyar) | CC BY-SA 4.0 | `distractor` yapılandırması 360 MB | **İndirildi** (90k eğitim + 7k doğrulama; `fullwiki` aynı sorular, alınmadı) |
| ucinlp/drop | Pasaj üzerinde sayma/karşılaştırma akıl yürütmesi | CC BY-SA 4.0 | 12 MB, 87k | **İndirildi** (77k + 10k) |
| google/boolq | Pasaja dayalı evet/hayır | CC BY-SA 3.0 | 5 MB, 13k | **İndirildi** (9k + 3k) |
| deepmind/narrativeqa | Uzun metin (öykü/senaryo) okuma-anlama | Apache-2.0 | 3,2 GB (öykü tam metinleri dahil) | Aday, indirilmedi |
| HuggingFaceTB/cosmopedia | Sentetik ders kitabı/öykü; kart: Mixtral-8x7B-Instruct-v0.1 (Apache-2.0) ile üretilmiş | Apache-2.0 | 92 GB, 31M (alt küme akışla) | **Toplandı** (2026-12-25): stanford 60M, auto_math_text 40M, stories 50M, wikihow 25M, openstax 15M, khanacademy 10M token = 200M (`data/processed/base/cosmo_*`); `web_samples_*` alınmadı (FineWeb-Edu ile örtüşür) |
| ytu-ce-cosmos/Cosmos-Turkish-Corpus-v1.0 | ~15B token Türkçe web; kart: URL tekilleştirmesi var, içerik tekilleştirmesi gerekebilir | CC BY 4.0 (kart teyit edildi) | 22,8 GB, 9,1M (alt küme akışla) | Aday |
| google/xquad (`tr`) | Türkçe pasajlı soru-cevap | CC BY-SA 4.0 | 0,2 MB, 1.190 | **İndirildi, yalnız değerlendirme** (eğitime girmez) |
| allenai/qasper | CS makaleleri üzerine soru-cevap | CC BY 4.0 | Yükleme betiği, boyut okunamadı | CS alan parçası için aday |
| Üretim (izinli modeller, `scripts/gen_data.py`) | Türkçe pasajlı soru-cevap (`tr_rc`, Türkçe Vikipedi pasajı + çeldirici), araç çağırma (`tool_call`, `tool_call_synth`; çalıştırılarak/şemayla doğrulanan) | Model beyaz listesi; DeepSeek API şartları 4.2 | 2.384 örnek | **Üretildi** (K42): `gen_tr_rc` 994 örnek 1,18M token, `gen_tools` 1.390 örnek 0,68M token (`data/processed/base/`); araç turları `chat_format.render_tool_dialogue` ile `<tool_call>`/`<tool_result>` işaretli |
| wikimedia/wikipedia `20231101.en` / `.tr`, In-Context Pretraining düzeni (Shi vd. 2024) | İlgili maddeler aynı bağlamda: multilingual-e5-small gömme → kNN (k=10) → açgözlü gezinti (`data/icp.py`); ön eğitim doğrulama ayrımındaki makaleler alınmaz | CC BY-SA 4.0 | EN 190.464 makale 154,8M token, TR 49.152 makale 51,6M token | **Hazır** (`data/raw/wiki_icp/{en,tr}.ordered.jsonl`, `wiki_icp_*`); komşu benzerliği EN 0,848 / TR 0,853, rastgele çift 0,729 / 0,735 |
| wikimedia/wikipedia `20231101.tr` pasajları | `tr_rc` üretiminin kaynak pasajları (`--fetch-passages`, giriş bölümleri, 400–1200 karakter; ön eğitim doğrulama ayrımındaki makaleler alınmaz) | CC BY-SA 4.0 | 3.000 pasaj, 1.706 makale | **İndirildi** (`data/raw/rc/wiki_tr_passages.jsonl`) |

İndirilenler `data/raw/rc/<set>/` altında (git'e girmez), HF sürümü: squad_v2 3ffb306f, hotpot_qa 1908d6af, drop 95cda593, boolq 35b264d0, xquad 51adfef1.

**Okuma-anlama ön eğitim metni (K41):** `rc_squad`, `rc_hotpot`, `rc_drop`, `rc_boolq` kaynakları `data/raw/rc/` altındaki eğitim dosyalarını RAFT biçimine çevirir (doğru belge + çeldiriciler, belge numaralı cevap, %20'sinde doğru belge yok → "The documents do not contain the answer."). Ölçülen boyut: 125k örnek, ~425M karakter (≈ ~100M token, tahmin).
```powershell
.\.venv\Scripts\python.exe scripts\build_pretrain_v4.py --sources rc_squad,rc_hotpot,rc_drop,rc_boolq
```

### Alınmayanlar (2026-12-24 taraması)
- mandarjoshi/trivia_qa: lisans "unknown". stanfordnlp/coqa: "other", parçaları ticari olmayan lisanslı.
- HuggingFaceTB/smoltalk: ana bileşeni Llama-3.1-405B-Instruct ile üretilmiş.
- glaiveai/glaive-function-calling-v2, Team-ACE/ToolACE, NousResearch/hermes-function-calling-v1: Apache-2.0 etiketli ama kart üretimde kullanılan modeli söylemiyor (üretim yöntemi belirsiz → ilke gereği alınmaz).
- Salesforce/xlam-function-calling-60k: CC BY 4.0, kart erişimi giriş istiyor; okunmadan alınmaz.
- google-research-datasets/natural_questions: CC BY-SA 3.0 ama 58 GB; boş disk 41 GB. Şimdilik dışarıda.
- allenai/quac: etiket MIT, kart dosya sunmuyor (yükleme betiği); açılıp lisansı okunmadan alınmaz.

### Kurulan karışım (2026-12-30, K45, BPE v2, `--mix-base`)
`data/processed/bpe_train_base.bin`: **1.788.799.311 eğitim token'ı** (3,6 GB), `bpe_val_base.bin`: 4,0M doğrulama token'ı (kaynak başına eğitim payıyla orantılı 4.096 token'lık rastgele parçalar, karışık; Vikipedi ICP için aynı dağılımdaki v4 Vikipedi doğrulaması); kaynak dökümü `bpe_train_base.manifest.json`. Tarif `pretrain_v4.BASE_MIX` / `BASE_REPEAT`, tohum 20261226; her kaynaktan 65.536 token'lık rastgele bloklar alınıp karıştırılır (blok içi sıra, dolayısıyla ICP komşuluğu korunur). Taban model alan bilgisi taşımaz (K38, K45): arXiv CS ve yerel CS belgeleri çıkarıldı (LoRA alan parçasına kalır), kod ve Stack Exchange yalnız yapı/JSON ve akıl yürütme için az tutuldu. İlk kurulum (2026-12-26, 1,95B; kod %15,4, Stack Exchange %7,2, arXiv+yerel %3,1) K28'in CS ağırlığını taşıyordu.

| Bileşen | Kaynak | Token | Pay |
|---|---|---|---|
| Genel İngilizce eğitici metin | FineWeb-Edu | 600M | %33,5 |
| Türkçe web | FineWeb2-HQ TR | 500M | %28,0 |
| Vikipedi, ICP düzeni | wiki_icp_en 150M + wiki_icp_tr 50M | 200M | %11,2 |
| Sentetik ders kitabı/öykü | Cosmopedia (6 alt küme) | 200M | %11,2 |
| Pasajlı okuma-anlama, RAFT biçimi | SQuAD v2 19,6M, HotpotQA 88,1M, DROP 10,6M, BoolQ 6,0M (hepsi) | 124M | %6,9 |
| Kod (yapı, JSON, akıl yürütme) | v4 kod | 120M | %6,7 |
| Stack Exchange (soru-cevap biçimi) | v4 | 40M | %2,2 |
| Türkçe pasajlı soru-cevap, araç çağırma | DeepSeek üretimi; `gen_tr_rc` ×2, `gen_tools` ×3 tekrar | 4,4M | %0,2 |

Not: üretim payı önerilen %5'in çok altında (bütçe 1,5 $); araç çağırma ve sohbet asıl olarak SFT aşamasında verilecek. ICP kaynaklarının kendi doğrulama payı yok (doğrulama ayrımındaki makaleler toplanırken atlanır); yerine v4 `wiki_en`/`wiki_tr` doğrulaması kullanılır. Ölçek denemesi için ilk 200M token ayrı dosya: `bpe_train_base_200m.bin`. Tokenizer değişirse bütün `data/processed/base` ve `rc` yeniden token'a çevrilmeli.

```powershell
.\.venv\Scripts\python.exe scripts\build_pretrain_v4.py --sources cosmo_stanford,cosmo_auto_math_text,cosmo_stories,cosmo_wikihow,cosmo_openstax,cosmo_khanacademy --out data/processed/base
.\.venv\Scripts\python.exe scripts\build_pretrain_v4.py --prepare-icp en,tr --out data/processed/base
.\.venv\Scripts\python.exe scripts\build_pretrain_v4.py --sources wiki_icp_tr,wiki_icp_en,gen_tr_rc,gen_tools --out data/processed/base
.\.venv\Scripts\python.exe scripts\build_pretrain_v4.py --mix-base
```

## LLM ile veri üretimi (OpenRouter veya doğrudan DeepSeek API)
Kod: `scripts/gen_data.py`, `src/mergen/datagen/`. Lisans beyaz listesi, USD bütçe sınırı, kaldığı yerden devam; kod örnekleri testleriyle çalıştırılır, geçmeyen atılır. Her kayıt **kimlik süzgecinden** geçer: başka bir modelin adı (DeepSeek, OpenAI, GPT, Claude, Qwen, Gemini, Llama, Mistral…), "büyük dil modeliyim" kalıbı veya Çince karakter taşıyan çıktı atılır (K42).

### Doğrudan DeepSeek API (2026-12-25, api-docs.deepseek.com ve cdn.deepseek.com/policies)
- Model `deepseek-flash` → DeepSeek-V4.1-Flash-1214 ağırlıkları (HF kartı `license:mit`). `deepseek-v4-pro` beyaz listede değil (gerekmedi).
- Açık Platform Hizmet Şartları (yayım 2026-04-22, yürürlük 2026-04-29) 4.2: çıktıların hakları kullanıcıya devredilir; girdiler ve çıktılar "training other models (such as model distillation)" için kullanılabilir. Çıktıya lisans geçmez, atıf şartı yok. Gemma'daki gibi "çıktıyla eğitilen model türevdir" maddesi **yok**.
- Uyulacaklar: üretilen içerik yayımlanırsa yapay zeka üretimi olduğu belirtilir (8.1; veri seti yayımlanırsa kartına yazılır); "DeepSeek" adı/logosu izinsiz kullanılmaz (5.2): model ve veri DeepSeek adını taşımaz.
- Gizlilik: Kullanım Şartları 4.3'e göre DeepSeek girdi/çıktıları anonimleştirerek hizmet geliştirmede kullanabilir. İstemlerimizde kişisel veri yok (Vikipedi pasajları ve kendi araç tanımlarımız).
- Fiyat (USD / 1M token, yoğun saat; yoğun olmayan saatlerde yarısı): giriş önbellekte $0,006, önbellek dışı $0,30, çıkış $1,20. Yoğun saatler hafta içi 01–04 ve 06–10 UTC (TSİ 04–07 ve 09–13). Harcama sayacı güvenli tarafta kalmak için hep yoğun saat fiyatıyla hesaplar.
- Düşünme modu kapalı (`thinking: disabled`); JSON çıktı (`response_format: json_object`). Hesap başına eşzamanlı istek sınırı 2.500; bakiye ve sınır aynı hesabın bütün anahtarlarında ortak.

### İzinli modeller (fiyatlar OpenRouter API'sinden 2026-12-09, USD / 1M token)
| Model | Lisans | Giriş | Çıkış | Not |
|---|---|---|---|---|
| deepseek/deepseek-v4.1-flash-1017 | MIT | 0,020 | 0,200 | İlk aday |
| qwen/qwen4-35b-a3b | Apache-2.0 | 0,024 | 0,144 | En ucuz; ilk aday |
| z-ai/glm-5.3-flash | MIT | 0,042 | 0,184 | Aday |
| openai/gpt-oss-20b | Apache-2.0 | 0,030 | 0,130 | Türkçesi pilotta görülecek |
| mistralai/mistral-small-3.2-24b-instruct | Apache-2.0 | 0,075 | 0,200 | |
| deepseek/deepseek-v4-flash | MIT | 0,090 | 0,180 | |
| qwen/qwen3.5-9b | Apache-2.0 | 0,085 | 0,125 | Küçük |
| openai/gpt-oss-120b | Apache-2.0 | 0,090 | 0,360 | |
| deepseek/deepseek-v4.1-flash | MIT | 0,120 | 0,480 | |
| qwen/qwen3-coder-next | Apache-2.0 | 0,120 | 0,800 | Kod için |
| mistralai/mistral-small-2603 | Apache-2.0 | 0,150 | 0,600 | |
| deepseek/deepseek-v3.2 | MIT | 0,280 | 0,420 | Kalite referansı |
| qwen/qwen3-235b-a22b-2507 | Apache-2.0 | 0,090 | 0,550 | Kalite referansı |
| deepseek/deepseek-r1-0528 | MIT (distilasyon açıkça serbest) | 0,500 | 2,150 | Pahalı |

Kullanılmayan: Gemma, Llama, GLM-5.3 (özel lisans), Nemotron, MiniMax, Qwen2.5-72B, kapalı modeller, `~...-latest` takma adları. Güncel liste: `python scripts/gen_data.py --list`.

### Görevler
| Görev | Ne üretir | Doğrulama |
|---|---|---|
| textbook | Ders kitabı tarzı CS metni (ön eğitim) | ≥150 kelime, doğru dil |
| cs_qa | Kısa/orta/uzun CS soru-cevap | JSON, doğru dil |
| code | Python görevi + çözüm + assert testleri | Testlerle çalıştırılır |
| smalltalk | 1–3 turlu küçük sohbet (Mergen kimliği) | JSON, doğru dil |
| persona | Rastgele persona kartıyla sohbet; kart sistem istemi olur | JSON, doğru dil |
| unknown | Bilinemeyecek sorular + dürüst "bilemem" | JSON, doğru dil |
| tool_call | Araç listesiyle kullanıcı isteği; senaryolar: tek çağrı %45, iki bağımsız çağrı %20, araç gerekmez %13, araç yok %12, eksik bilgi sor %10. 12 gerçek araç (`datagen/tools.py`: hesap makinesi, birim, tarih, metin, zamanlayıcı, benzetimli robot hareket/sensör) | Çağrılar şemaya göre doğrulanır ve gerçekten çalıştırılır; son cevap gerçek sonuçla ikinci çağrıda yazılır ve sonuçtaki sayıyı içermeli |
| tool_call_synth | Üretici her örnekte alana özgü 2–5 yeni araç icat eder (OpenAI/LangChain biçimi; robot kolu, tekerlekli ve insansı robot, sensör, GPIO, akıllı ev…); senaryolar: tek çağrı %40, sıralı (ikinci çağrı ilk sonucu kullanır) %25, iki bağımsız çağrı %12, eksik bilgi sor %11, araç gerekmez %12. Araç sonuçları ortamın parçası olarak üreticiden gelir | Araç tanımı ve her çağrı tanıma göre denetlenir (ad, tip, enum, zorunlu argüman); sıralı çağrıda ikinci çağrı ilk sonuçtaki bir değeri aynen ya da kullanıcının verdiği sayıyla işlenmiş hâliyle (42° + 3° → 45°) kullanmalı; son cevap son sonuçtaki sayıyı içermeli. Modele gösterilen tanımda yalnız name/description/parameters kalır |
| tr_rc | Türkçe Vikipedi pasajı üzerine 2–3 soru, açıklayıcı cevap; K41 biçiminde (Belge/Soru/Cevap, 2–4 çeldirici, %20 doğru belgesiz → "Belgelerde bu sorunun cevabı yok.") | Kanıt cümlesi ve kısa cevap pasajda harfi harfine geçmeli |

### Tahmini maliyet (2026-12-09, istem ~300 token)
Plan: SFT ~95.000 örnek (~29M çıkış token), ön eğitim ders kitabı metni ~240M token.

| Model | Pilot (35 çağrı) | SFT | Ön eğitim (240M) |
|---|---|---|---|
| qwen/qwen4-35b-a3b | $0,003 | $4,55 | $36,72 |
| z-ai/glm-5.3-flash | $0,003 | $5,99 | $47,94 |
| deepseek/deepseek-v4.1-flash-1017 | $0,003 | $6,11 | $49,80 |
| mistralai/mistral-small-3.2-24b-instruct | $0,004 | $6,98 | $54,75 |

### Kullanım
Anahtar yalnız kullanıcının kendi terminalinde ortam değişkeni olarak verilir (dosyaya yazılmaz):
```powershell
$env:OPENROUTER_API_KEY = "..."
.\.venv\Scripts\python.exe scripts\gen_data.py --pilot --models deepseek/deepseek-v4.1-flash-1017,qwen/qwen4-35b-a3b --budget 1
```
Çıktılar `data/gen/*.jsonl`. Asıl üretim görev görev ve bütçeli: `--task persona --model ... --n 15000 --budget 3`.

DeepSeek ile (anahtar gizli girişle, ekranda görünmez):
```powershell
$s = Read-Host "DeepSeek anahtarı" -AsSecureString; $env:DEEPSEEK_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($s))
.\.venv\Scripts\python.exe scripts\gen_data.py --fetch-passages 3000
.\.venv\Scripts\python.exe scripts\gen_data.py --provider deepseek --model deepseek-flash --pilot --tasks tool_call,tr_rc --budget 0.5
```

## Ücretsiz LLM katmanları
Her sağlayıcıda **tek hesap**; çok hesapla kota aşmak koşullara aykırı (OpenRouter §7.3 açıkça yasaklıyor).

| Sağlayıcı | Ücretsiz kota (teyit edilmeli) | Çıktıyla eğitim |
|---|---|---|
| Mistral (Free mode) | Konsoldaki limit sayfası | Metin serbest; Apache-2.0 modeller kullanılır |
| OpenRouter `:free` | 50 istek/gün (10$ kredi varsa 1.000) | Modelin lisansına bakılır |
| Groq | 14 Aralık 2026'dan beri 10 istek/dk, 100 istek/gün | "Rakip hizmet" yasağı; gri alan |
| Cerebras | ~1M token/gün | "Rakip ürün" yasağı; gri alan |

Sıra: Mistral → OpenRouter `:free` → gerekirse Groq/Cerebras.
