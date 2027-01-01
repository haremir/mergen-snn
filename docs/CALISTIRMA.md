# Çalıştırma rehberi

Komutlar depo kökünden (`C:\Users\PC\Desktop\mergen-snn`) ve proje Python'uyla (`.venv\Scripts\python.exe`) çalıştırılır. Kurallar [AGENTS.md](../AGENTS.md), gerekçeler [HAFIZA.md](../HAFIZA.md).

## Kurulum
```powershell
uv sync
.venv\Scripts\python.exe -m pytest tests -q
```

Colab komut satırı aracı (bir kez): `colabapi` + `google-colab-cli>=0.8.1`, `UV_TOOL_DIR=C:\Users\PC\.uv-tools` altına kurulu (`C:\Users\PC\.uv-tools\bin\colabapi.exe`). `scripts/colab_common.py` önce `COLABAPI_BIN` ortam değişkenine, sonra PATH'e, sonra bu yola bakar. Giriş ve Drive onayını kullanıcı kendi terminalinde yapar; Drive OAuth bağlantısı doğrudan CLI çıktısından açılmalıdır.

## Eğitim (yerelde deneme)
```powershell
.venv\Scripts\python.exe scripts\train_lm.py --config configs\small\s1_hybrid.yaml --device cpu --max_steps 10
```
- Koşu adı `training.run_name`; kayıtlar `checkpoints/<koşu>_step*.pt`, `_best.pt`, `_final.pt`.
- `--resume` kaldığı yerden sürdürür. Birden çok yapılandırma: `scripts/run_queue.py` (bitmiş koşuyu atlar).
- Elektrik kesintisine karşı (yerel): `training.checkpoint_minutes: 10` (dakika bazlı kayıt), `checkpoint_keep: 1` (yalnız en yeni adım kaydı), `checkpoint_weights: false` (hafif kopya yok; epoch kaydı adım kayıtlarını, final kaydı epoch kayıtlarını siler). Kayıtlar geçici dosyaya yazılıp diske zorlanır ve tek hamlede yerine konur (`save_atomic`); `resume: auto` okunamayan kayıtta bir öncekine düşer, yarım `.pt.tmp` dosyalarını siler. Örnek: `configs/base/b0_pilot_10m.yaml`.

## Eğitim (Colab)
Küçük deney kuyruğu (17M, üç koşu):
```powershell
.venv\Scripts\python.exe scripts\colab_small.py --gpu A100
```
A100 yoksa `--gpu L4`. Drive bağlanamazsa `--no-drive` (veri oturum açılmadan önce 20 MB'lık parçalar halinde xz ile sıkıştırılır (`data/processed/_upload_cache/`, ~%46'ya iner), yüklenir ve VM'de açılır; kayıtlar VM diskinde kalır; VM düşerse yalnız indirilmiş kayıtlar kalır).

Tek yapılandırma: `scripts/colab_start.py --gpu A100 --config <yaml>`. SFT: `scripts/colab_sft.py --gpu A100 --base <pretrain dosyası>`.

### İzleme (eğitim sürerken iki süreç)
Oturumu açık tutar, çökerse kuyruğu sürdürür, bitince son kayıtları indirip oturumu kapatır:
```powershell
.venv\Scripts\python.exe scripts\small_keepalive.py --no-drive
```
30 dakikada bir durum yazar ve yalnız en güncel kayıtları indirir:
```powershell
.venv\Scripts\python.exe scripts\small_sync.py --no-drive
```
(`--no-drive` yalnız Drive'sız modda.) Çıktılar `logs/small_keepalive.log`, `logs/small_sync.log`. Tek koşu için genel karşılıkları `scripts/colab_keepalive.py` ve `scripts/colab_sync.py`.

Kurallar: tek hesap; eğitim sürerken yalnız okuma ve indirme; kod, yapılandırma veya oturum değiştirilmez.

Neye bakılır:
- `VAL alanlar | tr=.. en=.. code=.. qa=..` satırları düşmeli.
- `spk=` spike oranı; %2'nin altı ölü nöron belirtisi.
- `loss` NaN olursa veya 30 dakikadan uzun yeni satır gelmezse kullanıcıya haber verilir.
- Bilgisayar uyursa iki süreç de durur.

## Değerlendirme ve ölçüm
| Ne | Komut |
|---|---|
| Metin üret | `scripts\generate.py --checkpoint checkpoints\s1_hybrid_final.pt --prompt "def fib(n):"` (sohbet modeli için `--chat`) |
| Modelleri aynı istemlerle karşılaştır | `scripts\sample_small.py --runs s1_hybrid_reg s1_hybrid s1_dense` |
| Sabit değerlendirme seti | `scripts\eval_model.py --checkpoint <dosya> --tag <etiket>` → `runs/eval/` |
| Beceri ölçümü (34M karnesi, K51): araç çağırma (`tools_v2`: robot + görülmemiş şema), kısa Türkçe belgeden okuma (`rc_tr_short`), XQuAD-tr, SQuAD, alan kaybı | `scripts\eval_skills.py --checkpoint <dosya>` (taban model); ince ayarlı model için `--rc-format chat`; yalnız bazı görevler: `--tasks tools rc_short` (sonuç dosyasındaki diğer görevler korunur) → `runs/eval/skills_<etiket>.json` |
| CPU hız, bellek, spike ve seyrek hesap ölçümü | `scripts\bench_cpu.py` (Pi'de de çalışır; `--threads`, `--runs`) |
| Sohbet arayüzü | `scripts\chat_ui.py --checkpoint <sft dosyası>` |

## Veri
| Ne | Komut |
|---|---|
| Ön eğitim verisi v4 | `scripts\build_pretrain_v4.py --sources ...` sonra `--mix` |
| SFT verisi (K49: sohbet + araç + belgeden okuma) | `scripts\build_sft_data.py --mix k49` → `scripts\prepare_sft_data.py --jsonl data/sft/train_v3.jsonl --output_dir data/sft/train_bin_v3 --max_seq_len 2048` (val için `val_v3` → `val_bin_v3`) → Colab: `scripts\colab_sft.py --gpu A100 --no-drive --base <taban ağırlık> --lr 1e-4` |
| LLM ile veri üretimi | `scripts\gen_data.py --pilot ...` (ayrıntı [VERI.md](VERI.md)) |
| Tokenizer (16K BPE v2'yi yeniden üretmek) | `scripts\train_tokenizer_massive.py` |
| RAG derlemi ve indeksi | `scripts\fetch_rag_corpus.py` → `scripts\build_rag_index.py` → `scripts\rag_search.py --query "..."` |
