"""SFT'yi Colab'da çalıştırır, bitince modeli indirir ve oturumu kapatır.

Önkoşul: pretrain ağırlıkları Drive'da (colab_start.py eğitimi bıraktığı yer) ve bu
depodaki değişiklikler GitHub'a push edilmiş olmalı.

Kullanım (kendi terminalinde; Drive onayı istenebilir):
    python scripts/colab_sft.py --gpu A100
"""

import argparse
import tempfile
import time
from pathlib import Path

from colab_common import (
    DEFAULT_SESSION, LOCAL_CKPT_DIR, REMOTE_CKPT_DIR, REMOTE_REPO, ROOT,
    balance, colab, log, remote, session_exists,
)

SETUP = f"""
import os, subprocess
def run(*cmd): subprocess.run(cmd, check=True)
if os.path.exists({REMOTE_REPO!r}): run("git", "-C", {REMOTE_REPO!r}, "pull", "--ff-only")
else: run("git", "clone", "https://github.com/haremir/mergen-snn.git", {REMOTE_REPO!r})
run("pip", "install", "-q", "snntorch", "pyyaml", "tokenizers")
print("KURULUM_TAMAM")
"""
CHUNK = 20 * 1024 * 1024
FILES = [  # (yerel, uzak)
    (ROOT / "data/sft/train_bin/sft_train.bin", "data/sft/train_bin/sft_train.bin"),
    (ROOT / "data/sft/train_bin/sft_mask.bin", "data/sft/train_bin/sft_mask.bin"),
    (ROOT / "data/sft/train_bin/sft_meta.json", "data/sft/train_bin/sft_meta.json"),
    (ROOT / "data/sft/val_bin/sft_train.bin", "data/sft/val_bin/sft_train.bin"),
    (ROOT / "data/sft/val_bin/sft_mask.bin", "data/sft/val_bin/sft_mask.bin"),
    (ROOT / "data/sft/val_bin/sft_meta.json", "data/sft/val_bin/sft_meta.json"),
]
REMOTE_OUT = f"{REMOTE_CKPT_DIR}/stage9b_hybrid_100m_sft.pt"
REMOTE_LOG = "/content/drive/MyDrive/mergen/sft.log"


def upload(session: str, local: Path, remote_rel: str) -> None:
    target = f"{REMOTE_REPO}/{remote_rel}"
    size = local.stat().st_size
    prepare = f"import os; os.makedirs(os.path.dirname({target!r}), exist_ok=True); print('SIZE', os.path.getsize({target!r}) if os.path.exists({target!r}) else 0)"
    if f"SIZE {size}" in remote(prepare, session).stdout:
        return
    log(f"Yükleniyor: {remote_rel} ({size / 1e6:.0f} MB)")
    with tempfile.TemporaryDirectory() as tmp, open(local, "rb") as source:
        index = 0
        while block := source.read(CHUNK):
            part = Path(tmp) / f"part{index:03d}"
            part.write_bytes(block)
            if colab("upload", "-s", session, str(part), f"/content/{part.name}", timeout=600).returncode != 0:
                raise SystemExit(f"Yükleme başarısız: {part.name}")
            mode = "wb" if index == 0 else "ab"
            remote(f"import os\nwith open({target!r}, {mode!r}) as f: f.write(open('/content/{part.name}','rb').read())\nos.remove('/content/{part.name}')", session)
            index += 1
    if f"SIZE {size}" not in remote(f"import os; print('SIZE', os.path.getsize({target!r}))", session).stdout:
        raise SystemExit(f"Eksik yüklendi: {remote_rel}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default=DEFAULT_SESSION)
    parser.add_argument("--gpu", default="A100")
    parser.add_argument("--base", default="stage9b_hybrid_100m_best.pt", help="Drive'daki pretrain dosyası")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", default="5e-5")
    args = parser.parse_args()

    for local, _ in FILES:
        if not local.exists():
            raise SystemExit(f"Yok: {local} (önce build_sft_data.py ve prepare_sft_data.py)")
    if not session_exists(args.session):
        log(f"Oturum açılıyor: {args.session} ({args.gpu})")
        if colab("new", "-s", args.session, "--gpu", args.gpu, interactive=True).returncode != 0:
            raise SystemExit("Oturum açılamadı.")
    log("DRIVE: bağlantı çıkarsa tarayıcıda onayı sonuna kadar ver, SONRA bu pencerede Enter'a bas. GPU bu sırada ücretli çalışıyor.")
    colab("drivemount", "-s", args.session, interactive=True)
    if "DRIVE True" not in remote("import os; print('DRIVE', os.path.isdir('/content/drive/MyDrive'))", args.session).stdout:
        raise SystemExit("Drive bağlanamadı; çıktı kaybolacağı için SFT başlatılmadı.")
    base = f"{REMOTE_CKPT_DIR}/{args.base}"
    if "VAR" not in remote(f"import os; print('VAR' if os.path.exists({base!r}) else 'YOK')", args.session).stdout:
        raise SystemExit(f"Drive'da pretrain dosyası yok: {base}")

    setup = remote(SETUP, args.session, timeout=900)
    if "KURULUM_TAMAM" not in setup.stdout:
        raise SystemExit(f"Kurulum başarısız:\n{setup.stdout[-1500:]}\n{setup.stderr[-1500:]}")
    for local, remote_rel in FILES:
        upload(args.session, local, remote_rel)

    launch = f"""
import os, subprocess, sys
env = dict(os.environ, PYTHONPATH={REMOTE_REPO + '/src'!r}, PYTHONUNBUFFERED="1")
with open({REMOTE_LOG!r}, "w") as out:
    subprocess.Popen([sys.executable, "scripts/train_sft.py", "--checkpoint", {base!r}, "--output", {REMOTE_OUT!r},
                      "--sft-dir", "data/sft/train_bin", "--val-dir", "data/sft/val_bin",
                      "--epochs", "{args.epochs}", "--batch-size", "{args.batch_size}", "--lr", "{args.lr}"],
                     stdout=out, stderr=subprocess.STDOUT, cwd={REMOTE_REPO!r}, env=env, start_new_session=True)
print("BASLATILDI")
"""
    if "BASLATILDI" not in remote(launch, args.session).stdout:
        raise SystemExit("SFT başlatılamadı.")
    log(f"SFT çalışıyor (log: {REMOTE_LOG}). Bitene kadar izleniyor...")

    poll = f"""
import subprocess
running = subprocess.run(["pgrep", "-f", "scripts/train_sft.py"], capture_output=True).returncode == 0
lines = open({REMOTE_LOG!r}, encoding="utf-8", errors="replace").read().splitlines()
print("RUN", running); print("\\n".join("L " + l.split("train_sft: ")[-1] for l in lines[-3:]))
"""
    misses = 0
    while True:
        time.sleep(120)
        out = remote(poll, args.session).stdout
        if "RUN" not in out:
            misses += 1
            if misses >= 5 and session_exists(args.session) is False:
                raise SystemExit("Oturum düştü; Drive'daki sft.log'a bakın.")
            continue
        misses = 0
        log(" | ".join(l[2:] for l in out.splitlines() if l.startswith("L "))[-300:])
        if "RUN True" not in out:
            break

    LOCAL_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    target = LOCAL_CKPT_DIR / Path(REMOTE_OUT).name
    part = target.with_suffix(".part")
    if colab("download", "-s", args.session, REMOTE_OUT, str(part), timeout=1800).returncode == 0 and part.exists():
        part.replace(target)
        log(f"İndirildi: {target}")
        colab("stop", "-s", args.session)
        log(f"Oturum kapatıldı. {balance()}")
    else:
        log(f"İNDİRİLEMEDİ; oturum açık bırakıldı, dosya Drive'da: {REMOTE_OUT}")


if __name__ == "__main__":
    main()
