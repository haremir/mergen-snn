"""Colab oturumu açar, ortamı kurar ve eğitimi (kaldığı yerden) başlatır.

Kullanım (kendi terminalinde; Drive onayı istenebilir):
    python scripts/colab_start.py --gpu A100
Oturum süresi dolduğunda aynı komutu tekrar çalıştırmak eğitime devam eder.
"""

import argparse
import tempfile
from pathlib import Path

from colab_common import (
    DEFAULT_SESSION, REMOTE_LOG, REMOTE_REPO, ROOT,
    colab, launch_code, log, remote, session_exists,
)

REPO_URL = "https://github.com/haremir/mergen-snn.git"
TRAIN_DATA_URL = "https://drive.google.com/file/d/1QBIu78Kmnugfi2tPsqohd7jbpKP382Sy/view?usp=sharing"
TRAIN_DATA_SIZE = 4_000_000_000
VAL_FILE = ROOT / "data/processed/bpe_val_v3b.bin"
CHUNK = 20 * 1024 * 1024

SETUP_CODE = f"""
import os, subprocess
def run(*cmd):
    subprocess.run(cmd, check=True)
if os.path.exists({REMOTE_REPO!r}):
    run("git", "-C", {REMOTE_REPO!r}, "pull", "--ff-only")
else:
    run("git", "clone", {REPO_URL!r}, {REMOTE_REPO!r})
run("pip", "install", "-q", "snntorch", "pyyaml", "tokenizers", "gdown")
os.makedirs({REMOTE_REPO + '/data/processed'!r}, exist_ok=True)
target = {REMOTE_REPO + '/data/processed/bpe_train_v3c.bin'!r}
if not os.path.exists(target) or os.path.getsize(target) != {TRAIN_DATA_SIZE}:
    run("gdown", "--fuzzy", {TRAIN_DATA_URL!r}, "-O", target)
assert os.path.getsize(target) == {TRAIN_DATA_SIZE}, "eğitim verisi eksik indi"
print("COMMIT:", subprocess.check_output(["git", "-C", {REMOTE_REPO!r}, "log", "-1", "--oneline"]).decode().strip())
print("KURULUM_TAMAM")
"""


def upload_val(session: str) -> None:
    """Doğrulama dosyasını parça parça yükler (tek seferde yükleme güvenilmez)."""
    remote_path = f"{REMOTE_REPO}/data/processed/{VAL_FILE.name}"
    size = VAL_FILE.stat().st_size
    check = remote(f"import os; print('SIZE', os.path.getsize({remote_path!r}) if os.path.exists({remote_path!r}) else 0)", session)
    if f"SIZE {size}" in check.stdout:
        return
    log(f"Doğrulama verisi yükleniyor ({size / 1e6:.0f} MB)...")
    with tempfile.TemporaryDirectory() as tmp, open(VAL_FILE, "rb") as source:
        index = 0
        while block := source.read(CHUNK):
            part = Path(tmp) / f"part{index:03d}"
            part.write_bytes(block)
            if colab("upload", "-s", session, str(part), f"/content/{part.name}", timeout=600).returncode != 0:
                raise SystemExit(f"Yükleme başarısız: {part.name}")
            mode = "wb" if index == 0 else "ab"
            remote(
                f"import os\nwith open({remote_path!r}, {mode!r}) as f: f.write(open('/content/{part.name}', 'rb').read())\n"
                f"os.remove('/content/{part.name}')", session,
            )
            index += 1
    check = remote(f"import os; print('SIZE', os.path.getsize({remote_path!r}))", session)
    if f"SIZE {size}" not in check.stdout:
        raise SystemExit("Doğrulama verisi eksik yüklendi.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default=DEFAULT_SESSION)
    parser.add_argument("--gpu", default="T4", help="T4, L4, A100 ...")
    parser.add_argument("--config", required=True, help="Eğitim yapılandırması (configs/...)")
    args = parser.parse_args()

    if not VAL_FILE.exists():
        raise SystemExit(f"Yok: {VAL_FILE}")
    if not session_exists(args.session):
        log(f"Oturum açılıyor: {args.session} ({args.gpu})")
        if colab("new", "-s", args.session, "--gpu", args.gpu, interactive=True).returncode != 0:
            raise SystemExit("Oturum açılamadı.")

    log("Drive bağlanıyor (onay bağlantısı çıkarsa tamamla)...")
    log("DRIVE: bağlantı çıkarsa tarayıcıda onayı sonuna kadar ver, SONRA bu pencerede Enter'a bas. GPU bu sırada ücretli çalışıyor.")
    colab("drivemount", "-s", args.session, interactive=True)
    mounted = remote("import os; print('DRIVE', os.path.isdir('/content/drive/MyDrive'))", args.session)
    if "DRIVE True" not in mounted.stdout:
        raise SystemExit("Drive bağlanamadı; kayıtlar kaybolacağı için eğitim başlatılmadı.")

    log("Kurulum (veri indirme birkaç dakika sürebilir)...")
    setup = remote(SETUP_CODE, args.session, timeout=1800)
    if "KURULUM_TAMAM" not in setup.stdout:
        raise SystemExit(f"Kurulum başarısız:\n{setup.stdout[-2000:]}\n{setup.stderr[-2000:]}")
    log(next(l for l in setup.stdout.splitlines() if l.startswith("COMMIT:")))
    upload_val(args.session)

    result = remote(launch_code(args.config), args.session)
    if "BASLATILDI" not in result.stdout and "ZATEN_CALISIYOR" not in result.stdout:
        raise SystemExit(f"Eğitim başlatılamadı:\n{result.stdout}\n{result.stderr}")
    log(f"Eğitim çalışıyor. Log: {REMOTE_LOG}")
    log(f"Şimdi iki ayrı terminalde:\n  python scripts/colab_keepalive.py --session {args.session}\n"
        f"  python scripts/colab_sync.py --session {args.session}")


if __name__ == "__main__":
    main()
