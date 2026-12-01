"""Setup Colab environment for Stage 8."""

import os
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from colab_exec import exec_on_colab

SESSION = "mergen-stage8-100m"

COLAB_SCRIPT = r"""
import os, subprocess, shutil, time

print("--- CLONING MERGEN-SNN REPO ---")
os.chdir("/content")
if os.path.exists("/content/mergen-snn"):
    shutil.rmtree("/content/mergen-snn", ignore_errors=True)

subprocess.run(["git", "clone", "https://github.com/haremir/mergen-snn.git"], check=True)

print("--- INSTALLING DEPENDENCIES ---")
subprocess.run([
    "pip", "install", "-q",
    "snntorch", "pyyaml", "rich", "numpy", "datasets", "tokenizers", "gdown"
], check=True)

subprocess.run([
    "pip", "install", "-q", "-e", "/content/mergen-snn", "--no-deps"
], check=True)

for d in ["/content/mergen-snn/data/processed", "/content/mergen-snn/checkpoints", "/content/mergen-snn/runs"]:
    os.makedirs(d, exist_ok=True)

target = "/content/mergen-snn/data/processed/bpe_train_v3c.bin"
expected_size = 4_000_000_000
if not os.path.exists(target) or os.path.getsize(target) != expected_size:
    if os.path.exists(target):
        os.remove(target)
    print("--- DOWNLOADING bpe_train_v3c.bin FROM GOOGLE DRIVE ---")
    t0 = time.time()
    subprocess.run([
        "gdown", "--fuzzy",
        "https://drive.google.com/file/d/1QBIu78Kmnugfi2tPsqohd7jbpKP382Sy/view?usp=sharing",
        "-O", target
    ], check=True)
    dt = time.time() - t0
    sz = os.path.getsize(target)
    print(f"Downloaded bpe_train_v3c.bin: {sz:,} bytes in {dt:.1f}s ({sz/(1024*1024)/max(dt, 0.1):.1f} MB/s)")
    assert sz == expected_size, f"Expected {expected_size} bytes, got {sz}"
else:
    print(f"bpe_train_v3c.bin already present: {os.path.getsize(target):,} bytes")

print("--- VERIFYING GIT LOG ---")
res = subprocess.check_output(["git", "-C", "/content/mergen-snn", "log", "-1", "--oneline"]).decode()
print("Latest commit:", res.strip())
print("SETUP COMPLETED SUCCESSFULLY!")
"""

def main():
    print(f"Setting up {SESSION}...")
    res = exec_on_colab(COLAB_SCRIPT, session=SESSION, timeout=600)
    print("STDOUT:")
    print(res.stdout)
    if res.stderr:
        print("STDERR:")
        print(res.stderr)
    return res.returncode

if __name__ == "__main__":
    sys.exit(main())
