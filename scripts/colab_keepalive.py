"""Colab oturumunu açık tutar ve eğitime göz kulak olur. Claude token'ı harcamaz.

    python scripts/colab_keepalive.py

- Belirli aralıkla oturuma küçük bir istek gönderir (boşta kapanmasın).
- Eğitim çökerse kaldığı yerden yeniden başlatır.
- Eğitim bitince son modeli indirir ve oturumu kapatır (compute unit yanmasın).
Colab'ın azami oturum süresini aşamaz; oturum düşerse sesle haber verir.
Bilgisayar uyursa script de durur.
"""

import argparse
import ctypes
import sys
import time

from colab_common import (
    DEFAULT_SESSION, colab, launch_code, log, remote, session_exists, status, sync_checkpoints,
)


def keep_pc_awake() -> None:
    """Script çalışırken Windows'un uykuya geçmesini engeller."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def alarm() -> None:
    for _ in range(5):
        print("\a", end="", flush=True)
        time.sleep(0.6)


def stop_session(session: str) -> None:
    log("Oturum kapatılıyor...")
    colab("stop", "-s", session)


def watch(session: str, config, interval: int, max_restarts: int, stop_when_done: bool) -> int:
    """config: tek yapılandırma yolu ya da yeniden başlatmada çalıştırılacak hazır Colab kodu (callable)."""
    relaunch = config if callable(config) else (lambda: launch_code(config))
    keep_pc_awake()
    restarts = failures = beats = 0
    log(f"Nöbet başladı: {session} (her {interval} sn). Durdurmak için Ctrl+C.")
    while True:
        info = status(session)
        if info is None:
            failures += 1
            log(f"Oturum yanıt vermedi ({failures}).")
            if failures >= 5 and session_exists(session) is False:
                log("OTURUM DÜŞTÜ. Devam etmek için: python scripts/colab_start.py")
                alarm()
                return 1
        else:
            failures = 0
            beats += 1
            if info["finished"] and not info["running"]:
                log("Eğitim tamamlandı.")
                downloaded = sync_checkpoints(session, info["files"])
                if stop_when_done and downloaded:
                    stop_session(session)
                alarm()
                return 0
            if not info["running"]:
                if restarts >= max_restarts:
                    log("Eğitim tekrar tekrar duruyor. Son satırlar:")
                    print("\n".join(info["tail"]))
                    if stop_when_done and sync_checkpoints(session, info["files"]):
                        stop_session(session)  # son kayıtlar indirildi; indirilemezse oturum açık kalır
                    alarm()
                    return 1
                restarts += 1
                log(f"Eğitim çalışmıyor, yeniden başlatılıyor ({restarts}/{max_restarts}).")
                remote(relaunch(), session)
            elif beats % 10 == 1:
                log(f"Çalışıyor. {info['step'][-160:]}")
        time.sleep(interval)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default=DEFAULT_SESSION)
    parser.add_argument("--config", required=True, help="Eğitim yapılandırması (configs/...)")
    parser.add_argument("--interval", type=int, default=60, help="İstek aralığı (sn)")
    parser.add_argument("--max-restarts", type=int, default=3)
    parser.add_argument("--no-stop", action="store_true", help="İş bitince oturumu kapatma")
    args = parser.parse_args()
    try:
        sys.exit(watch(args.session, args.config, args.interval, args.max_restarts, not args.no_stop))
    except KeyboardInterrupt:
        log("Nöbet durduruldu; oturum açık bırakıldı.")


if __name__ == "__main__":
    main()
