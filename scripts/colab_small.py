"""Küçük model deneylerini tek Colab oturumunda sırayla çalıştırır (varsayılan: spike seviyesi taraması).

Eğitim verisi config'lerin `data.train_bin` dosyasıdır (hepsinde aynı olmalı).
Drive modunda önce (bir kez, kendin) bu dosyayı Google Drive'da "Drive'ım/mergen/" klasörüne yükle.
Sonra kendi terminalinde:
    python scripts/colab_small.py --gpu A100
    python scripts/colab_small.py --gpu L4 --configs configs/small/s1_hybrid.yaml
Oturum düşerse aynı komut kaldığı yerden sürdürür (bitmiş koşular atlanır).
İzleme: python scripts/small_sync.py ve python scripts/small_keepalive.py

Drive bağlanamazsa (HTTP 400 gibi):
    python scripts/colab_small.py --gpu L4 --no-drive
Veri oturum açılmadan önce xz ile sıkıştırılır (~%46'ya iner), parça parça yüklenir, VM'de açılır; kayıtlar VM diskinde tutulur ve
small_sync.py ile bilgisayara indirilir. Bu modda small_* scriptleri de --no-drive ile çalıştırılır.
"""

import argparse
import os
import sys

import yaml

if "--no-drive" in sys.argv:
    os.environ["MERGEN_REMOTE_BASE"] = "/content/mergen_out"

from colab_common import (  # noqa: E402  (ortam değişkeni içe aktarmadan önce ayarlanmalı)
    REMOTE_LOG, REMOTE_REPO, ROOT, colab, compressed_parts, log, queue_launch_code, remote, session_exists,
    upload_file,
)

REPO_URL = "https://github.com/haremir/mergen-snn.git"
CONFIGS = ["configs/spike_levels/s2_l8.yaml", "configs/spike_levels/s2_l1.yaml",
           "configs/spike_levels/s2_l32.yaml", "configs/spike_levels/s2_dense.yaml"]


def train_bin(configs: list) -> str:
    """Config'lerin ortak eğitim verisi (depo köküne göre yol)."""
    paths = {yaml.safe_load(open(ROOT / c, encoding="utf-8"))["data"]["train_bin"] for c in configs}
    if len(paths) != 1:
        raise SystemExit(f"Kuyruktaki config'ler farklı eğitim verisi kullanıyor: {sorted(paths)}")
    return paths.pop()


def val_paths(configs: list) -> list:
    """Config'lerin doğrulama dosyaları (`val_bin` ve `val_files`), depo köküne göre, tekrarsız."""
    out = []
    for c in configs:
        data = yaml.safe_load(open(ROOT / c, encoding="utf-8"))["data"]
        for path in [data["val_bin"], *(data.get("val_files") or {}).values()]:
            if path not in out:
                out.append(path)
    return out


def setup_code(data: str) -> str:
    drive_data = f"/content/drive/MyDrive/mergen/{os.path.basename(data)}"
    size = (ROOT / data).stat().st_size
    return f"""
import os, shutil, subprocess
def run(*cmd):
    subprocess.run(cmd, check=True)
if os.path.exists({REMOTE_REPO!r}):
    run("git", "-C", {REMOTE_REPO!r}, "pull", "--ff-only")
else:
    run("git", "clone", {REPO_URL!r}, {REMOTE_REPO!r})
run("pip", "install", "-q", "pyyaml", "tokenizers")
target = {REMOTE_REPO + '/' + data!r}
os.makedirs(os.path.dirname(target), exist_ok=True)
if not os.path.exists({drive_data!r}):
    print("VERI_YOK")
else:
    if not os.path.exists(target) or os.path.getsize(target) != {size}:
        shutil.copyfile({drive_data!r}, target)
    assert os.path.getsize(target) == {size}, "eğitim verisi eksik kopyalandı"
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
    data = train_bin(args.configs)
    if not (ROOT / data).exists():
        raise SystemExit(f"Yok: {data}")

    vals = val_paths(args.configs)
    for path in vals:
        if not (ROOT / path).exists():
            raise SystemExit(f"Yok: {path}")
    uploads = ([data] if args.no_drive else []) + vals
    for path in uploads:  # sıkıştırma GPU zamanı yakmasın diye oturumdan önce
        compressed_parts(ROOT / path)
    if not session_exists(args.session):
        log(f"Oturum açılıyor: {args.session} ({args.gpu})")
        if colab("new", "-s", args.session, "--gpu", args.gpu, interactive=True).returncode != 0:
            raise SystemExit("Oturum açılamadı.")

    if args.no_drive:
        log("Kurulum (Drive yok; depo ve paketler)...")
        setup = remote(setup_code(data), args.session, timeout=1800)
        if "VERI_YOK" not in setup.stdout and "KURULUM_TAMAM" not in setup.stdout:
            raise SystemExit(f"Kurulum başarısız:\n{setup.stdout[-2000:]}\n{setup.stderr[-2000:]}")
        upload_file(ROOT / data, f"{REMOTE_REPO}/{data}", args.session, compress=True)
    else:
        log("DRIVE: bağlantı çıkarsa tarayıcıda onayı sonuna kadar ver, SONRA bu pencerede Enter'a bas. GPU bu sırada ücretli çalışıyor.")
        colab("drivemount", "-s", args.session, interactive=True)
        mounted = remote("import os; print('DRIVE', os.path.isdir('/content/drive/MyDrive'))", args.session)
        if "DRIVE True" not in mounted.stdout:
            raise SystemExit("Drive bağlanamadı; kayıtlar kaybolacağı için eğitim başlatılmadı. "
                             "Drive'sız denemek için: --no-drive")

        log(f"Kurulum ({data} Drive'dan kopyalanıyor)...")
        setup = remote(setup_code(data), args.session, timeout=1800)
        if "VERI_YOK" in setup.stdout:
            raise SystemExit(f"Drive'da yok: {os.path.basename(data)}. Önce dosyayı Drive'ım/mergen/ klasörüne yükle.")
        if "KURULUM_TAMAM" not in setup.stdout:
            raise SystemExit(f"Kurulum başarısız:\n{setup.stdout[-2000:]}\n{setup.stderr[-2000:]}")
        log(next(l for l in setup.stdout.splitlines() if l.startswith("COMMIT:")))
    for path in vals:
        upload_file(ROOT / path, f"{REMOTE_REPO}/{path}", args.session, compress=True)

    result = remote(queue_launch_code(args.configs), args.session)
    if "BASLATILDI" not in result.stdout and "ZATEN_CALISIYOR" not in result.stdout:
        raise SystemExit(f"Eğitim başlatılamadı:\n{result.stdout}\n{result.stderr}")
    log(f"Kuyruk çalışıyor ({len(args.configs)} koşu). Log: {REMOTE_LOG}")
    flag = " --no-drive" if args.no_drive else ""
    configs = "" if args.configs == CONFIGS else " --configs " + " ".join(args.configs)
    log(f"Şimdi iki ayrı terminalde:\n  python scripts/small_keepalive.py{flag}{configs}\n"
        f"  python scripts/small_sync.py{flag}")


if __name__ == "__main__":
    main()
