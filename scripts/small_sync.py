"""Küçük model kuyruğunun durumunu yazar ve yalnızca en güncel kayıtları bilgisayara indirir.

    python scripts/small_sync.py                    # 30 dakikada bir
    python scripts/small_sync.py --no-drive         # kayıtlar VM diskindeyse
    python scripts/small_sync.py --every 20 --once

İndirilenler checkpoints/ altına gelir: her koşunun en yeni ağırlığı, en iyisi ve finali;
--no-drive modunda kaldığı yerden sürdürmek için en yeni tam kayıt da (eskileri silinir).
Çıktı ayrıca logs/small_sync.log dosyasına yazılır.
"""

import os
import sys

if "--no-drive" in sys.argv:
    os.environ["MERGEN_REMOTE_BASE"] = "/content/mergen_out"
os.environ["MERGEN_DONE_MARK"] = "KUYRUK_TAMAM"

import argparse  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from colab_common import ROOT, log  # noqa: E402


class _Tee:
    def __init__(self, stream, path: Path):
        self.stream, self.file = stream, open(path, "a", encoding="utf-8")

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stream.flush()


def tee_output(path: Path) -> None:
    """Ekrana yazılanı aynı zamanda bir log dosyasına da ekler."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout = _Tee(sys.stdout, path)


def main() -> None:
    from colab_sync import report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default="mergen-small")
    parser.add_argument("--no-drive", action="store_true")
    parser.add_argument("--every", type=float, default=30, help="Dakika")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    tee_output(ROOT / "logs" / "small_sync.log")
    try:
        while not report(args.session) and not args.once:
            time.sleep(args.every * 60)
        if not args.once:
            log("Kuyruk tamamlandı; eşitleme bitti.")
    except KeyboardInterrupt:
        log("Eşitleme durduruldu.")


if __name__ == "__main__":
    main()
