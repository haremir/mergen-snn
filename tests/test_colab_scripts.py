"""Colab scriptleri: gerçek Colab olmadan durum okuma, indirme seçimi ve nöbet kararları."""

import io
import json
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import colab_common as common  # noqa: E402
import colab_keepalive as keepalive  # noqa: E402


def test_remote_status_reads_only_latest_run(tmp_path, monkeypatch):
    log = tmp_path / "train.log"
    log.write_text(
        f"{common.DONE_MARK}: eski\n{common.RUN_MARK}\n"
        "x lm_trainer: Step 5/9 | loss=3.2\nx lm_trainer: VAL Step 4 | val_loss=3.1\n",
        encoding="utf-8",
    )
    (tmp_path / "a_step5_weights.pt").write_bytes(b"123")
    code = common._STATUS_CODE.replace(
        "__ARGS__", json.dumps([str(log), str(tmp_path), common.DONE_MARK, common.RUN_MARK])
    )
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0))
    out = io.StringIO()
    with redirect_stdout(out):
        exec(code, {})
    info = json.loads(out.getvalue().split("STATUS::")[1])
    assert info["running"] and not info["finished"]
    assert "loss=3.2" in info["step"] and "val_loss=3.1" in info["val"]
    assert info["files"][0][:2] == ["a_step5_weights.pt", 3]


def test_downloads_newest_weights_best_and_final():
    files = [["m_step1_weights.pt", 1, 1.0], ["m_step2_weights.pt", 1, 2.0], ["m_step2.pt", 9, 2.0],
             ["m_best.pt", 1, 1.5], ["m_final.pt", 1, 3.0]]
    assert [f[0] for f in common.pick_downloads(files)] == ["m_step2_weights.pt", "m_best.pt", "m_final.pt"]


def test_launch_code_is_valid_python():
    compile(common.launch_code("configs/x.yaml"), "launch", "exec")


def info(running, finished):
    return {"running": running, "finished": finished, "step": "", "tail": [], "files": []}


@pytest.mark.parametrize("states, downloaded, exit_code, restarts, stopped", [
    ([info(True, False), info(False, True)], True, 0, 0, True),   # bitti: indir, kapat
    ([info(False, True)], False, 0, 0, False),                    # indirilemediyse kapatma
    ([info(False, False)] * 3, True, 1, 2, True),                 # sürekli çöküyor
])
def test_keepalive_decisions(monkeypatch, states, downloaded, exit_code, restarts, stopped):
    queue, launched, stops = list(states), [], []
    monkeypatch.setattr(keepalive, "status", lambda s: queue.pop(0))
    monkeypatch.setattr(keepalive, "remote", lambda *a, **k: launched.append(1))
    monkeypatch.setattr(keepalive, "sync_checkpoints", lambda *a: downloaded)
    monkeypatch.setattr(keepalive, "stop_session", lambda s: stops.append(s))
    monkeypatch.setattr(keepalive, "keep_pc_awake", lambda: None)
    monkeypatch.setattr(keepalive, "alarm", lambda: None)
    monkeypatch.setattr(keepalive.time, "sleep", lambda s: None)
    assert keepalive.watch("s", "c", 1, 2, True) == exit_code
    assert len(launched) == restarts and bool(stops) == stopped


def test_keepalive_reports_lost_session(monkeypatch):
    monkeypatch.setattr(keepalive, "status", lambda s: None)
    monkeypatch.setattr(keepalive, "session_exists", lambda s: False)
    for name in ("keep_pc_awake", "alarm"):
        monkeypatch.setattr(keepalive, name, lambda: None)
    monkeypatch.setattr(keepalive.time, "sleep", lambda s: None)
    assert keepalive.watch("s", "c", 1, 2, True) == 1


def test_upload_survives_hung_commands_and_resumes(tmp_path, monkeypatch):
    """Takılan uzak komut tekrar denenir, başarısız parça yeniden gönderilir, var olan parça atlanır."""
    vm = tmp_path / "vm"
    vm.mkdir()
    local = tmp_path / "veri.bin"
    local.write_bytes(bytes(range(256)) * 41)  # 10.496 bayt
    monkeypatch.setattr(common, "CHUNK", 3000)
    monkeypatch.setattr(common, "UPLOAD_DIR", str(vm))
    monkeypatch.setattr(common.time, "sleep", lambda s: None)
    (vm / "_yukleme_veri.bin.0001").write_bytes(local.read_bytes()[3000:6000])  # önceki denemeden kalan
    calls = {"remote": 0, "upload": []}

    def fake_remote(code, session, timeout=60):
        calls["remote"] += 1
        if calls["remote"] == 1:  # ilk komut takılır
            return subprocess.CompletedProcess([], -1, "", "zaman aşımı")
        out = io.StringIO()
        with redirect_stdout(out):
            exec(code, {})
        return subprocess.CompletedProcess([], 0, out.getvalue(), "")

    def fake_colab(*args, **kwargs):
        if args[0] == "upload":
            src, dst = args[3], args[4]
            calls["upload"].append(Path(dst).name)
            if calls["upload"].count(Path(dst).name) == 1 and dst.endswith("0002"):
                return subprocess.CompletedProcess([], 1, "", "ağ hatası")
            Path(dst).write_bytes(Path(src).read_bytes())
        return subprocess.CompletedProcess([], 0, "", "")

    monkeypatch.setattr(common, "remote", fake_remote)
    monkeypatch.setattr(common, "colab", fake_colab)
    target = vm / "data" / "veri.bin"
    common.upload_file(local, str(target), "s")
    assert target.read_bytes() == local.read_bytes()
    assert "_yukleme_veri.bin.0001" not in calls["upload"]
    assert not list(vm.glob("_yukleme_*"))
    calls["upload"].clear()
    common.upload_file(local, str(target), "s")  # zaten tamam: hiçbir şey gönderilmez
    assert calls["upload"] == []


def test_upload_compressed_parts_roundtrip(tmp_path, monkeypatch):
    """xz parçaları önbellekte üretilir, yüklenir, VM'de açılarak birleştirilir; ikinci çağrı yeniden sıkıştırmaz."""
    vm = tmp_path / "vm"
    vm.mkdir()
    local = tmp_path / "veri.bin"
    local.write_bytes(bytes(range(256)) * 41)
    monkeypatch.setattr(common, "CHUNK", 3000)
    monkeypatch.setattr(common, "UPLOAD_DIR", str(vm))
    monkeypatch.setattr(common, "UPLOAD_CACHE", tmp_path / "cache")
    real_parts = common.compressed_parts
    monkeypatch.setattr(common, "compressed_parts", lambda f, workers=None: real_parts(f, workers=1))
    uploaded = []

    def fake_remote(code, session, timeout=60):
        out = io.StringIO()
        with redirect_stdout(out):
            exec(code, {})
        return subprocess.CompletedProcess([], 0, out.getvalue(), "")

    def fake_colab(*args, **kwargs):
        if args[0] == "upload":
            uploaded.append(Path(args[4]).name)
            Path(args[4]).write_bytes(Path(args[3]).read_bytes())
        return subprocess.CompletedProcess([], 0, "", "")

    monkeypatch.setattr(common, "remote", fake_remote)
    monkeypatch.setattr(common, "colab", fake_colab)
    target = vm / "data" / "veri.bin"
    common.upload_file(local, str(target), "s", compress=True)
    assert target.read_bytes() == local.read_bytes()
    assert uploaded == [f"_yukleme_veri.bin.{i:04d}.xz" for i in range(4)]
    assert not list(vm.glob("_yukleme_*"))
    parts = list((tmp_path / "cache").rglob("*.xz"))
    stamps = [p.stat().st_mtime_ns for p in parts]
    assert len(parts) == 4 and real_parts(local, workers=1) and stamps == [p.stat().st_mtime_ns for p in parts]
