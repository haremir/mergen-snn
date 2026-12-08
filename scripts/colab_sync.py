"""Belirli aralıklarla sonuçları ekrana basar ve modeli yerele indirir.

    python scripts/colab_sync.py              # 30 dakikada bir
    python scripts/colab_sync.py --every 60   # saatte bir
    python scripts/colab_sync.py --once
"""

import argparse
import time

from colab_common import DEFAULT_SESSION, balance, log, status, sync_checkpoints


def report(session: str) -> bool:
    """Bir tur rapor + indirme. Eğitim bittiyse True."""
    info = status(session)
    if info is None:
        log("Oturuma ulaşılamadı.")
        return False
    print("\n" + "=" * 78)
    log(f"Durum: {'ÇALIŞIYOR' if info['running'] else 'BİTTİ' if info['finished'] else 'DURMUŞ'}")
    for title, key in (("Adım", "step"), ("Doğrulama", "val"), ("Alanlar", "domains")):
        line = info[key].split("lm_trainer: ")[-1] if info[key] else "henüz yok"
        print(f"  {title:<10} {line}")
    print(f"  {'Colab':<10} {balance()}")
    if not info["running"] and not info["finished"]:
        print("\n".join("    " + line for line in info["tail"]))
    sync_checkpoints(session, info["files"])
    print("=" * 78)
    return info["finished"] and not info["running"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default=DEFAULT_SESSION)
    parser.add_argument("--every", type=float, default=30, help="Dakika")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    try:
        while not report(args.session) and not args.once:
            time.sleep(args.every * 60)
    except KeyboardInterrupt:
        log("Eşitleme durduruldu.")


if __name__ == "__main__":
    main()
