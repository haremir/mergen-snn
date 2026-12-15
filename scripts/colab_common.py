"""Colab komut satırı aracı (colabapi) için ortak yardımcılar.

colab_start.py, colab_keepalive.py ve colab_sync.py bunu kullanır.
Tek hesapla çalışır; hangi hesapla giriş yaptıysan o kullanılır.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL_CKPT_DIR = ROOT / "checkpoints"

DEFAULT_SESSION = "mergen-stage9"
REMOTE_REPO = "/content/mergen-snn"
REMOTE_CKPT_DIR = "/content/drive/MyDrive/mergen/checkpoints"
REMOTE_LOG = "/content/drive/MyDrive/mergen/train.log"
DONE_MARK = "Final model kaydedildi"
RUN_MARK = "=== YENI KOSU ==="

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def log(message: str) -> None:
    print(f"[{time.strftime('%d.%m %H:%M:%S')}] {message}", flush=True)


def colab(*args: str, stdin: str = None, timeout: int = 120, interactive: bool = False):
    """colabapi komutu çalıştırır. interactive=True ise terminal kullanıcıya bırakılır."""
    cmd = ["uv", "tool", "run", "colabapi", "raw", "--", *args]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    if interactive:
        return subprocess.run(cmd, env=env)
    return run_with_timeout(cmd, stdin, timeout, env)


def run_with_timeout(cmd, stdin, timeout, env=None):
    """Süre dolunca tüm süreç ağacını öldürür.

    subprocess.run yalnız ilk süreci öldürür; uv'nin alt süreçleri boruları açık
    tuttuğu için çağrı sonsuza kadar asılı kalabiliyor.
    """
    process = subprocess.Popen(
        cmd, stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        encoding="utf-8", errors="replace", env=env, start_new_session=sys.platform != "win32",
    )
    try:
        out, err = process.communicate(stdin, timeout=timeout)
        return subprocess.CompletedProcess(cmd, process.returncode, out, err)
    except subprocess.TimeoutExpired:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
        else:
            os.killpg(process.pid, signal.SIGKILL)
        try:
            process.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            pass
        return subprocess.CompletedProcess(cmd, -1, "", "zaman aşımı")


def remote(code: str, session: str, timeout: int = 60):
    """Colab çekirdeğinde Python kodu çalıştırır."""
    return colab("exec", "-s", session, "--timeout", str(timeout), stdin=code, timeout=timeout + 30)


_STATUS_CODE = r"""
import glob, json, os, subprocess
log_path, ckpt_dir, done, mark = __ARGS__
lines = []
if os.path.exists(log_path):
    with open(log_path, "rb") as f:
        f.seek(0, 2)
        f.seek(max(f.tell() - 200000, 0))
        lines = f.read().decode("utf-8", "replace").split(mark)[-1].splitlines()
def last(key):
    return next((l for l in reversed(lines) if key in l), "")
running = subprocess.run(["pgrep", "-f", "scripts/(train_lm|run_queue).py"], capture_output=True).returncode == 0
files = [[os.path.basename(p), os.path.getsize(p), os.path.getmtime(p)] for p in glob.glob(ckpt_dir + "/*.pt")]
print("STATUS::" + json.dumps({
    "running": running, "finished": any(done in l for l in lines),
    "step": last("| loss="), "val": last("VAL Step"), "domains": last("VAL alanlar"),
    "tail": lines[-8:], "files": files,
}))
"""


def status(session: str):
    """Eğitimin durumunu döndürür; oturuma ulaşılamazsa None."""
    code = _STATUS_CODE.replace("__ARGS__", json.dumps([REMOTE_LOG, REMOTE_CKPT_DIR, DONE_MARK, RUN_MARK]))
    result = remote(code, session)
    for line in result.stdout.splitlines():
        if line.startswith("STATUS::"):
            return json.loads(line[len("STATUS::"):])
    return None


def session_exists(session: str):
    """True / False; sunucu sorgulanamazsa None."""
    result = colab("sessions", timeout=90)
    if result.returncode != 0:
        return None
    return session in result.stdout


def pick_downloads(files) -> list:
    """İndirilecek dosyalar: en yeni ağırlık ve en iyi model (optimizer'lı büyük dosyalar Drive'da kalır)."""
    weights = [f for f in files if f[0].endswith("_weights.pt")]
    picked = [max(weights, key=lambda f: f[2])] if weights else []
    picked += [f for f in files if f[0].endswith("_best.pt")]
    return picked


def sync_checkpoints(session: str, files, keep_weights: int = 2) -> bool:
    """Yerelde olmayan veya eskiyen dosyaları indirir. Hepsi güncelse True."""
    LOCAL_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, size, mtime in pick_downloads(files):
        target = LOCAL_CKPT_DIR / name
        if target.exists() and target.stat().st_size == size and target.stat().st_mtime >= mtime:
            continue
        part = target.with_suffix(f".{os.getpid()}.part")  # iki script çakışmasın
        log(f"İndiriliyor: {name} ({size / 1e6:.0f} MB)")
        result = colab("download", "-s", session, f"{REMOTE_CKPT_DIR}/{name}", str(part), timeout=1800)
        if result.returncode == 0 and part.exists() and part.stat().st_size == size:
            part.replace(target)  # yarım indirme eski dosyanın üstüne yazmasın
            log(f"İndirildi: checkpoints/{name}")
        else:
            part.unlink(missing_ok=True)
            ok = False
            log(f"İndirilemedi: {name} {result.stderr.strip()[-200:]}")

    # Yalnızca bu koşunun eski adım ağırlıklarını temizle
    prefixes = {f[0].split("_step")[0] for f in files if "_step" in f[0]}
    for prefix in prefixes:
        local = sorted(LOCAL_CKPT_DIR.glob(f"{prefix}_step*_weights.pt"), key=lambda p: p.stat().st_mtime)
        for old in local[:-keep_weights]:
            old.unlink(missing_ok=True)
    return ok


def balance() -> str:
    result = colab("usage", timeout=90)
    lines = [l.strip() for l in result.stdout.splitlines() if "balance" in l.lower() or "rate" in l.lower()]
    return " | ".join(lines) or "bakiye okunamadı"


def launch_code(config: str) -> str:
    """Eğitimi arka planda başlatan (zaten çalışıyorsa dokunmayan) Colab kodu."""
    return f"""
import os, subprocess, sys
if subprocess.run(["pgrep", "-f", "scripts/(train_lm|run_queue).py"], capture_output=True).returncode == 0:
    print("ZATEN_CALISIYOR")
else:
    os.makedirs({REMOTE_CKPT_DIR!r}, exist_ok=True)
    env = dict(os.environ, PYTHONPATH={REMOTE_REPO + '/src'!r}, PYTHONUNBUFFERED="1")
    with open({REMOTE_LOG!r}, "a") as out:
        out.write({RUN_MARK + chr(10)!r})
        out.flush()
        subprocess.Popen([sys.executable, "scripts/train_lm.py", "--config", {config!r},
                          "--resume", "auto", "--checkpoint_dir", {REMOTE_CKPT_DIR!r}],
                         stdout=out, stderr=subprocess.STDOUT, cwd={REMOTE_REPO!r},
                         env=env, start_new_session=True)
    print("BASLATILDI")
"""


CHUNK = 20 * 1024 * 1024


def upload_file(local: Path, remote_path: str, session: str) -> None:
    """Dosyayı parça parça yükler (tek seferde yükleme güvenilmez); zaten aynı boyuttaysa atlar."""
    import tempfile
    size = local.stat().st_size
    check = remote(f"import os; print('SIZE', os.path.getsize({remote_path!r}) if os.path.exists({remote_path!r}) else 0)", session)
    if f"SIZE {size}" in check.stdout:
        return
    log(f"Yükleniyor: {local.name} ({size / 1e6:.0f} MB)")
    remote(f"import os; os.makedirs(os.path.dirname({remote_path!r}), exist_ok=True)", session)
    with tempfile.TemporaryDirectory() as tmp, open(local, "rb") as source:
        index = 0
        while block := source.read(CHUNK):
            part = Path(tmp) / f"part{index:03d}"
            part.write_bytes(block)
            if colab("upload", "-s", session, str(part), f"/content/{part.name}", timeout=600).returncode != 0:
                raise SystemExit(f"Yükleme başarısız: {local.name} {part.name}")
            mode = "wb" if index == 0 else "ab"
            remote(
                f"import os\nwith open({remote_path!r}, {mode!r}) as f: f.write(open('/content/{part.name}', 'rb').read())\n"
                f"os.remove('/content/{part.name}')", session,
            )
            index += 1
    check = remote(f"import os; print('SIZE', os.path.getsize({remote_path!r}))", session)
    if f"SIZE {size}" not in check.stdout:
        raise SystemExit(f"Eksik yüklendi: {local.name}")


def queue_launch_code(configs: list) -> str:
    """Birden çok yapılandırmayı sırayla eğiten çalıştırıcıyı arka planda başlatır."""
    return f"""
import os, subprocess, sys
if subprocess.run(["pgrep", "-f", "scripts/(train_lm|run_queue).py"], capture_output=True).returncode == 0:
    print("ZATEN_CALISIYOR")
else:
    os.makedirs({REMOTE_CKPT_DIR!r}, exist_ok=True)
    env = dict(os.environ, PYTHONPATH={REMOTE_REPO + '/src'!r}, PYTHONUNBUFFERED="1")
    with open({REMOTE_LOG!r}, "a") as out:
        out.write({RUN_MARK + chr(10)!r})
        out.flush()
        subprocess.Popen([sys.executable, "scripts/run_queue.py", "--checkpoint_dir", {REMOTE_CKPT_DIR!r},
                          *{list(configs)!r}],
                         stdout=out, stderr=subprocess.STDOUT, cwd={REMOTE_REPO!r},
                         env=env, start_new_session=True)
    print("BASLATILDI")
"""
