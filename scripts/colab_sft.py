"""SFT'yi Colab'da çalıştırır, bitince modeli indirir ve oturumu kapatır.

Önkoşul: SFT verisi hazır (`build_sft_data.py --mix k49`, `prepare_sft_data.py`) ve bu depodaki
değişiklikler GitHub'a push edilmiş olmalı.

Kullanım (kendi terminalinde):
    python scripts/colab_sft.py --gpu A100 --no-drive --base checkpoints/b1_a34m_epoch1_weights.pt
    python scripts/colab_sft.py --gpu A100 --base stage9b_hybrid_100m_best.pt   # Drive'daki pretrain
--no-drive: taban ağırlık ve SFT verisi bilgisayardan (xz ile sıkıştırılmış) yüklenir, çıktı VM diskinde
tutulur ve bitince indirilir. Drive modunda taban dosyası Drive'daki checkpoints klasöründe aranır.
"""

import argparse
import os
import sys
import time
from pathlib import Path

if "--no-drive" in sys.argv:
    os.environ["MERGEN_REMOTE_BASE"] = "/content/mergen_out"

from colab_common import (  # noqa: E402  (ortam değişkeni içe aktarmadan önce ayarlanmalı)
    DEFAULT_SESSION, LOCAL_CKPT_DIR, REMOTE_BASE, REMOTE_CKPT_DIR, REMOTE_REPO, ROOT,
    balance, colab, compressed_parts, log, remote, session_exists, upload_file,
)

SETUP = f"""
import os, subprocess
def run(*cmd): subprocess.run(cmd, check=True)
if os.path.exists({REMOTE_REPO!r}): run("git", "-C", {REMOTE_REPO!r}, "pull", "--ff-only")
else: run("git", "clone", "https://github.com/haremir/mergen-snn.git", {REMOTE_REPO!r})
run("pip", "install", "-q", "pyyaml", "tokenizers")
os.makedirs({REMOTE_CKPT_DIR!r}, exist_ok=True)
print("KURULUM_TAMAM")
"""
REMOTE_LOG = f"{REMOTE_BASE}/sft.log"
DATA_FILES = ("sft_train.bin", "sft_mask.bin", "sft_meta.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default=DEFAULT_SESSION)
    parser.add_argument("--gpu", default="A100")
    parser.add_argument("--no-drive", action="store_true", help="Drive yerine yükle, çıktıyı VM'de tut ve indir")
    parser.add_argument("--base", default="stage9b_hybrid_100m_best.pt",
                        help="--no-drive: yerel dosya yolu; Drive modu: Drive'daki pretrain dosyasının adı")
    parser.add_argument("--train-dir", default="data/sft/train_bin_v3")
    parser.add_argument("--val-dir", default="data/sft/val_bin_v3")
    parser.add_argument("--output", default=None, help="Çıktı dosya adı (varsayılan: <taban>_sft.pt)")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", default="5e-5")
    args = parser.parse_args()

    files = [Path(d) / f for d in (args.train_dir, args.val_dir) for f in DATA_FILES]
    for local in files:
        if not (ROOT / local).exists():
            raise SystemExit(f"Yok: {local} (önce build_sft_data.py ve prepare_sft_data.py)")
    stem = Path(args.base).stem.removesuffix("_weights").removesuffix("_best").removesuffix("_final")
    out_name = args.output or f"{stem}_sft.pt"
    remote_out = f"{REMOTE_CKPT_DIR}/{out_name}"
    if args.no_drive:
        base_local = ROOT / args.base
        if not base_local.exists():
            raise SystemExit(f"Yok: {args.base}")
        for local in [base_local, *(ROOT / f for f in files)]:  # sıkıştırma GPU zamanı yakmasın
            compressed_parts(local)
        base = f"{REMOTE_CKPT_DIR}/{base_local.name}"
    else:
        base = f"{REMOTE_CKPT_DIR}/{args.base}"

    if not session_exists(args.session):
        log(f"Oturum açılıyor: {args.session} ({args.gpu})")
        if colab("new", "-s", args.session, "--gpu", args.gpu, interactive=True).returncode != 0:
            raise SystemExit("Oturum açılamadı.")
    if not args.no_drive:
        log("DRIVE: bağlantı çıkarsa tarayıcıda onayı sonuna kadar ver, SONRA bu pencerede Enter'a bas. GPU bu sırada ücretli çalışıyor.")
        colab("drivemount", "-s", args.session, interactive=True)
        if "DRIVE True" not in remote("import os; print('DRIVE', os.path.isdir('/content/drive/MyDrive'))", args.session).stdout:
            raise SystemExit("Drive bağlanamadı; çıktı kaybolacağı için SFT başlatılmadı. Drive'sız: --no-drive")

    setup = remote(SETUP, args.session, timeout=900)
    if "KURULUM_TAMAM" not in setup.stdout:
        raise SystemExit(f"Kurulum başarısız:\n{setup.stdout[-1500:]}\n{setup.stderr[-1500:]}")
    if args.no_drive:
        upload_file(ROOT / args.base, base, args.session, compress=True)
    elif "VAR" not in remote(f"import os; print('VAR' if os.path.exists({base!r}) else 'YOK')", args.session).stdout:
        raise SystemExit(f"Drive'da pretrain dosyası yok: {base}")
    for local in files:
        upload_file(ROOT / local, f"{REMOTE_REPO}/{local.as_posix()}", args.session, compress=True)

    launch = f"""
import os, subprocess, sys
env = dict(os.environ, PYTHONPATH={REMOTE_REPO + '/src'!r}, PYTHONUNBUFFERED="1")
with open({REMOTE_LOG!r}, "w") as out:
    subprocess.Popen([sys.executable, "scripts/train_sft.py", "--checkpoint", {base!r}, "--output", {remote_out!r},
                      "--sft-dir", {Path(args.train_dir).as_posix()!r}, "--val-dir", {Path(args.val_dir).as_posix()!r},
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
                raise SystemExit(f"Oturum düştü; log: {REMOTE_LOG}")
            continue
        misses = 0
        log(" | ".join(l[2:] for l in out.splitlines() if l.startswith("L "))[-300:])
        if "RUN True" not in out:
            break

    LOCAL_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    target = LOCAL_CKPT_DIR / out_name
    part = target.with_suffix(".part")
    if colab("download", "-s", args.session, remote_out, str(part), timeout=1800).returncode == 0 and part.exists():
        part.replace(target)
        log(f"İndirildi: {target}")
        colab("stop", "-s", args.session)
        log(f"Oturum kapatıldı. {balance()}")
    else:
        log(f"İNDİRİLEMEDİ; oturum açık bırakıldı, dosya: {remote_out}")


if __name__ == "__main__":
    main()
