# Küçük model eğitimini izleme (Aşama 2b)

Bu not, eğitimi izleyen her araç (Claude Code, Antigravity'deki ajan) ve Harun için.
Komutlar depo kökünden (`C:\Users\PC\Desktop\mergen-snn`) ve proje Python'uyla
(`.venv\Scripts\python.exe`) çalıştırılır.

## Kurallar

- Tek Colab hesabı: harunemirhan826@gmail.com. Başka hesaba geçilmez, ikinci oturum açılmaz.
- Oturum adı: `mergen-small`. Kuyruk: `s1_hybrid_reg` → `s1_hybrid` → `s1_dense` (her biri 1B token, 4096 bağlam, ~17M parametre).
- Eğitim sürerken yalnız okuma ve indirme yapılır. Kod, yapılandırma veya Colab oturumu değiştirilmez.

## 18 Aralık durumu: Drive'sız mod

- A100 kapasitesi yoktu (HTTP 503), oturum **L4** ile açıldı (~2,7 birim/saat).
- Colab CLI ile Drive bağlanamadı (HTTP 400), bu yüzden `--no-drive` modu kullanılıyor:
  - Eğitim verisi bilgisayardan 20 MB'lık parçalarla yüklendi.
  - Kayıtlar VM diskinde `/content/mergen_out/checkpoints`, log `/content/mergen_out/train.log`.
  - **VM düşerse yalnız bilgisayara indirilmiş kayıtlar kalır.** Bu yüzden `small_sync.py` sürekli çalışmalı.

## Sürekli çalışan iki süreç

Oturumu açık tutar, çökerse kuyruğu sürdürür, bitince son kayıtları indirip oturumu kapatır:

```powershell
.venv\Scripts\python.exe scripts\small_keepalive.py --no-drive
```

30 dakikada bir durum yazar ve yalnız en güncel kayıtları `checkpoints/` altına indirir:

```powershell
.venv\Scripts\python.exe scripts\small_sync.py --no-drive
```

Çıktıları: `logs/small_keepalive.log`, `logs/small_sync.log`.

Oturum tamamen düşerse kurulumu baştan yapmak için (veri yeniden yüklenir):

```powershell
.venv\Scripts\python.exe scripts\colab_small.py --session mergen-small --gpu L4 --no-drive
```

## Neye bakılır

- `VAL alanlar | tr=.. en=.. code=.. qa=..` satırları: her 2000 adımda bir gelir, düşmeli.
- Spike oranı: `s1_hybrid_reg` için ~%20 civarında kalmalı; %2'nin altı ölü nöron demek.
- `loss` NaN olursa veya 30 dakikadan uzun yeni satır gelmezse Harun'a haber ver.
- Bilgisayar uyursa iki süreç de durur; keepalive bunu engellemeye çalışır.

Karar ölçütleri: [KUCUK_MODEL.md](KUCUK_MODEL.md).
