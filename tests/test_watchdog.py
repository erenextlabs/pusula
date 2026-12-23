"""GPU shell scripts exercised with local stand-ins for tmux and vLLM."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _stub(bin_dir, name, body):
    path = bin_dir / name
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(0o755)


@pytest.fixture
def bin_dir(tmp_path, monkeypatch):
    path = tmp_path / "bin"
    path.mkdir()
    monkeypatch.setenv("PATH", str(path) + os.pathsep + os.environ["PATH"])
    return path


def _watchdog(tmp_path, bin_dir, scenario, **settings):
    _stub(bin_dir, "tmux", """
case $1 in
  has-session)
    [[ -f $TEST_DIR/started ]] || exit 1
    if [[ $SCENARIO == progress && $(<"$TEST_DIR/clock") -lt 17 ]]; then
      touch -t "2026010100$(<"$TEST_DIR/clock")" "$ALIVE_FILE"
      exit 0
    fi
    if [[ $SCENARIO == crash ]]; then
      (( $(<"$TEST_DIR/clock") < $(<"$TEST_DIR/crash_at") ))
      exit $?
    fi
    touch "$TEST_DIR/done"
    exit 1 ;;
  new-session)
    echo "$4" >> "$TEST_DIR/started"
    echo "$(( $(<"$TEST_DIR/clock") + CRASH_DELAY ))" > "$TEST_DIR/crash_at" ;;
  kill-session) echo "$3" >> "$TEST_DIR/stopped" ;;
esac
""")
    _stub(bin_dir, "pkill", "exit 1\n")
    _stub(bin_dir, "sleep", 'if [[ $1 == 3 ]]; then echo "$(( $(<"$TEST_DIR/clock") + 3 ))" > "$TEST_DIR/clock"; fi\n')
    _stub(bin_dir, "date", 'if [[ $1 == +%s ]]; then cat "$TEST_DIR/clock"; else /bin/date "$@"; fi\n')
    (tmp_path / "clock").write_text("8")
    stage_log = tmp_path / "stage.log"
    stage_log.write_text("".join(f"stage line {n:02d}\n" for n in range(25)))
    env = dict(os.environ, TEST_DIR=str(tmp_path), SCENARIO=scenario, STAGE_LOG=str(stage_log),
               ALIVE_FILE="", CHECK="3", STALL="1", GRACE="0", FAST="2", MAX_FAST="2", MAX_RESTARTS="12",
               CRASH_DELAY="1")
    return subprocess.run(
        ["bash", str(SCRIPTS / "gpu_watchdog.sh"), str(tmp_path / "done"), "server command",
         "stage command", str(tmp_path / "output")],
        env={**env, **settings}, capture_output=True, text=True, timeout=5,
    )


def test_watchdog_stops_after_two_fast_crashes(tmp_path, bin_dir):
    # The stage dies between polls, and its exit is first noticed after the fast threshold.
    proc = _watchdog(tmp_path, bin_dir, "crash", STALL="100", GRACE="100")
    assert proc.returncode == 1
    assert "2 consecutive fast crashes" in proc.stdout and "after 3s" in proc.stdout
    assert (tmp_path / "started").read_text().splitlines() == ["server", "stage"] * 2
    assert (tmp_path / "stopped").read_text().splitlines()[-2:] == ["stage", "server"]
    assert "stage line 04" not in proc.stdout
    assert "stage line 05" in proc.stdout and "stage line 24" in proc.stdout


def test_watchdog_counts_slow_crashes_without_waiting_for_stall(tmp_path, bin_dir):
    proc = _watchdog(tmp_path, bin_dir, "crash", CRASH_DELAY="4", MAX_RESTARTS="1", STALL="100", GRACE="100")
    assert proc.returncode == 1
    assert "giving up after 1 restarts: stage exited" in proc.stdout
    assert (tmp_path / "started").read_text().splitlines() == ["server", "stage"] * 2


def test_watchdog_checks_marker_again_when_stage_exits(tmp_path, bin_dir):
    proc = _watchdog(tmp_path, bin_dir, "done", MAX_FAST="1")
    assert proc.returncode == 0
    assert "done marker found" in proc.stdout
    assert (tmp_path / "started").read_text().splitlines() == ["server", "stage"]


def test_watchdog_counts_log_mtime_as_progress(tmp_path, bin_dir):
    proc = _watchdog(tmp_path, bin_dir, "progress", ALIVE_FILE=str(tmp_path / "stage.log"))
    assert proc.returncode == 0
    assert "0 restarts" in proc.stdout


@pytest.mark.parametrize(
    ("server", "wait", "message"),
    [("exit 7", "60", "exited before becoming ready"),
     ('sleep 30 & child=$!\necho "$child" > child.pid\ntrap \'wait "$child"; exit 0\' TERM\nwait "$child"',
      "1", "did not become ready within 1s")],
)
def test_pipeline_fails_when_vllm_never_starts(tmp_path, bin_dir, server, wait, message):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    pipeline = shutil.copy(SCRIPTS / "pipeline.sh", scripts)
    _stub(bin_dir, "curl", "exit 1\n")
    _stub(bin_dir, "vllm", f"echo fake startup log\n{server}\n")
    proc = subprocess.run(["bash", pipeline, "test", "generate"], env=dict(os.environ, VLLM_WAIT=wait),
                          capture_output=True, text=True, timeout=6)
    assert proc.returncode == 1
    assert message in proc.stdout and "fake startup log" in proc.stderr
    assert not (tmp_path / "runs" / "test" / ".done" / "generate").exists()
    if wait == "1":
        with pytest.raises(ProcessLookupError):
            os.kill(int((tmp_path / "child.pid").read_text()), 0)
