"""Küçük model deneylerini (Aşama 2b) tek Colab oturumunda sırayla çalıştırır.

Önce (bir kez, kendin): data/processed/bpe_train_v4_1b.bin dosyasını Google Drive'da
"Drive'ım/mergen/" klasörüne yükle. Sonra kendi terminalinde:
    python scripts/colab_small.py --gpu A100
Oturum düşerse aynı komut kaldığı yerden sürdürür (bitmiş koşular atlanır).
İzleme: python scripts/small_sync.py ve python scripts/small_keepalive.py

Drive bağlanamazsa (HTTP 400 gibi):
    python scripts/colab_small.py --gpu L4 --no-drive
Veri bilgisayardan parça parça yüklenir (~45 dk), kayıtlar VM diskinde tutulur ve
small_sync.py ile bilgisayara indirilir. Bu modda small_* scriptleri de --no-drive ile çalıştırılır.
"""

import argparse
import os
import sys

if "--no-drive" in sys.argv:
    os.environ["MERGEN_REMOTE_BASE"] = "/content/mergen_out"

from colab_common import (  # noqa: E402  (ortam değişkeni içe aktarmadan önce ayarlanmalı)
    REMOTE_LOG, REMOTE_REPO, ROOT, colab, log, queue_launch_code, remote, session_exists, upload_file,
)

REPO_URL = "https://github.com/haremir/mergen-snn.git"
DRIVE_DATA = "/content/drive/MyDrive/mergen/bpe_train_v4_1b.bin"
DATA_SIZE = 2_000_027_648
CONFIGS = ["configs/small/s1_hybrid_reg.yaml", "configs/small/s1_hybrid.yaml", "configs/small/s1_dense.yaml"]
VAL_FILES = ["tr", "en", "code", "qa"]

SETUP_CODE = f"""
import os, shutil, subprocess
def run(*cmd):
    subprocess.run(cmd, check=True)
if os.path.exists({REMOTE_REPO!r}):
    run("git", "-C", {REMOTE_REPO!r}, "pull", "--ff-only")
else:
    run("git", "clone", {REPO_URL!r}, {REMOTE_REPO!r})
run("pip", "install", "-q", "snntorch", "pyyaml", "tokenizers")
target = {REMOTE_REPO + '/data/processed/bpe_train_v4_1b.bin'!r}
os.makedirs(os.path.dirname(target), exist_ok=True)
if not os.path.exists({DRIVE_DATA!r}):
    print("VERI_YOK")
else:
    if not os.path.exists(target) or os.path.getsize(target) != {DATA_SIZE}:
        shutil.copyfile({DRIVE_DATA!r}, target)
    assert os.path.getsize(target) == {DATA_SIZE}, "eğitim verisi eksik kopyalandı"
    print("COMMIT:", subprocess.check_output(["git", "-C", {REMOTE_REPO!r}, "log", "-1", "--oneline"]).decode().strip())
    print("KURULUM_TAMAM")
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default="mergen-small")
    parser.add_argument("--gpu", default="A100")
    parser.add_argument("--configs", nargs="+", default=CONFIGS)
    parser.add_argument("--no-drive", action="store_true", help="Drive yerine veriyi yükle, kayıtları VM'de tut")
    args = parser.parse_args()

    for name in VAL_FILES:
        if not (ROOT / f"data/processed/v4_val/{name}.bin").exists():
            raise SystemExit(f"Yok: data/processed/v4_val/{name}.bin")
    if not session_exists(args.session):
        log(f"Oturum açılıyor: {args.session} ({args.gpu})")
        if colab("new", "-s", args.session, "--gpu", args.gpu, interactive=True).returncode != 0:
            raise SystemExit("Oturum açılamadı.")

    if args.no_drive:
        log("Kurulum (Drive yok; depo ve paketler)...")
        setup = remote(SETUP_CODE, args.session, timeout=1800)
        if "VERI_YOK" not in setup.stdout and "KURULUM_TAMAM" not in setup.stdout:
            raise SystemExit(f"Kurulum başarısız:\n{setup.stdout[-2000:]}\n{setup.stderr[-2000:]}")
        upload_file(ROOT / "data/processed/bpe_train_v4_1b.bin",
                    f"{REMOTE_REPO}/data/processed/bpe_train_v4_1b.bin", args.session)
    else:
        log("DRIVE: bağlantı çıkarsa tarayıcıda onayı sonuna kadar ver, SONRA bu pencerede Enter'a bas. GPU bu sırada ücretli çalışıyor.")
        colab("drivemount", "-s", args.session, interactive=True)
        mounted = remote("import os; print('DRIVE', os.path.isdir('/content/drive/MyDrive'))", args.session)
        if "DRIVE True" not in mounted.stdout:
            raise SystemExit("Drive bağlanamadı; kayıtlar kaybolacağı için eğitim başlatılmadı. "
                             "Drive'sız denemek için: --no-drive")

        log("Kurulum (2 GB veri Drive'dan kopyalanıyor)...")
        setup = remote(SETUP_CODE, args.session, timeout=1800)
        if "VERI_YOK" in setup.stdout:
            raise SystemExit(f"Drive'da yok: {DRIVE_DATA}. Önce bpe_train_v4_1b.bin dosyasını Drive'ım/mergen/ klasörüne yükle.")
        if "KURULUM_TAMAM" not in setup.stdout:
            raise SystemExit(f"Kurulum başarısız:\n{setup.stdout[-2000:]}\n{setup.stderr[-2000:]}")
        log(next(l for l in setup.stdout.splitlines() if l.startswith("COMMIT:")))
    for name in VAL_FILES:
        upload_file(ROOT / f"data/processed/v4_val/{name}.bin", f"{REMOTE_REPO}/data/processed/v4_val/{name}.bin", args.session)

    result = remote(queue_launch_code(args.configs), args.session)
    if "BASLATILDI" not in result.stdout and "ZATEN_CALISIYOR" not in result.stdout:
        raise SystemExit(f"Eğitim başlatılamadı:\n{result.stdout}\n{result.stderr}")
    log(f"Kuyruk çalışıyor ({len(args.configs)} koşu). Log: {REMOTE_LOG}")
    flag = " --no-drive" if args.no_drive else ""
    log(f"Şimdi iki ayrı terminalde:\n  python scripts/small_keepalive.py{flag}\n"
        f"  python scripts/small_sync.py{flag}")


if __name__ == "__main__":
    main()
