"""Yapılandırmaları sırayla eğitir; bitmiş koşuyu (<run_name>_final.pt var) atlar, yarım kalanı sürdürür.

    python scripts/run_queue.py --checkpoint_dir DIR configs/small/s1_hybrid.yaml configs/small/s1_dense.yaml
"""

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    args = parser.parse_args()
    for config in args.configs:
        name = yaml.safe_load(open(config, encoding="utf-8"))["training"]["run_name"]
        if (Path(args.checkpoint_dir) / f"{name}_final.pt").exists():
            print(f"[kuyruk] {name} zaten bitmiş, atlanıyor", flush=True)
            continue
        print(f"[kuyruk] {name} başlıyor ({config})", flush=True)
        code = subprocess.run([sys.executable, "scripts/train_lm.py", "--config", config,
                               "--resume", "auto", "--checkpoint_dir", args.checkpoint_dir]).returncode
        if code != 0:
            sys.exit(f"[kuyruk] {name} hata kodu {code}; kuyruk durdu")
    print("[kuyruk] KUYRUK_TAMAM", flush=True)


if __name__ == "__main__":
    main()
