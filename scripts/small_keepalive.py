"""Küçük model kuyruğu (mergen-small) için nöbetçi: oturumu açık tutar, kuyruğu izler.

    python scripts/small_keepalive.py              # kayıtlar Drive'da
    python scripts/small_keepalive.py --no-drive   # kayıtlar VM diskinde (colab_small.py --no-drive ile)

- Dakikada bir oturuma küçük bir istek gönderir, Windows'un uykuya geçmesini engeller.
- Eğitim çökerse kuyruğu kaldığı yerden yeniden başlatır (bitmiş koşular atlanır).
- "[kuyruk] KUYRUK_TAMAM" görünce son kayıtları indirir ve oturumu kapatır (birim yanmasın).
Çıktı ayrıca logs/small_keepalive.log dosyasına yazılır.
"""

import os
import sys

if "--no-drive" in sys.argv:
    os.environ["MERGEN_REMOTE_BASE"] = "/content/mergen_out"
os.environ["MERGEN_DONE_MARK"] = "KUYRUK_TAMAM"

import argparse  # noqa: E402

from colab_common import ROOT, log, queue_launch_code  # noqa: E402
from colab_keepalive import watch  # noqa: E402
from colab_small import CONFIGS  # noqa: E402
from small_sync import tee_output  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default="mergen-small")
    parser.add_argument("--no-drive", action="store_true")
    parser.add_argument("--configs", nargs="+", default=CONFIGS, help="colab_small.py ile aynı kuyruk")
    parser.add_argument("--interval", type=int, default=60, help="İstek aralığı (sn)")
    parser.add_argument("--max-restarts", type=int, default=3)
    parser.add_argument("--no-stop", action="store_true", help="Kuyruk bitince oturumu kapatma")
    args = parser.parse_args()
    tee_output(ROOT / "logs" / "small_keepalive.log")
    try:
        sys.exit(watch(args.session, lambda: queue_launch_code(args.configs), args.interval,
                       args.max_restarts, not args.no_stop))
    except KeyboardInterrupt:
        log("Nöbet durduruldu; oturum açık bırakıldı.")


if __name__ == "__main__":
    main()
