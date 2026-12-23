"""GPU shell scripts exercised with local stand-ins for tmux and vLLM."""
import os
import shutil
import subprocess
import time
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


def _alive(pid, wait=2.0):
    """Whether the process still runs; a killed one gets a moment to end."""
    end = time.time() + wait
    while time.time() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        time.sleep(0.05)
    return True


def _bystander(name):
    """Another job of the same user, in its own session, whose command line reads ``name``."""
    return subprocess.Popen(["bash", "-c", 'exec -a "$0" /bin/sleep 60', name], start_new_session=True)


def _sessions(path):
    """The tmux session names a stub wrote down, without the part that belongs to the run."""
    return [line.lstrip("=").rsplit("-", 1)[0] for line in path.read_text().splitlines()]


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
    assert _sessions(tmp_path / "started") == ["server", "stage"] * 2
    assert _sessions(tmp_path / "stopped")[-2:] == ["stage", "server"]
    assert "stage line 04" not in proc.stdout
    assert "stage line 05" in proc.stdout and "stage line 24" in proc.stdout


def test_watchdog_counts_slow_crashes_without_waiting_for_stall(tmp_path, bin_dir):
    proc = _watchdog(tmp_path, bin_dir, "crash", CRASH_DELAY="4", MAX_RESTARTS="1", STALL="100", GRACE="100")
    assert proc.returncode == 1
    assert "giving up after 1 restarts: stage exited" in proc.stdout
    assert _sessions(tmp_path / "started") == ["server", "stage"] * 2


def test_watchdog_checks_marker_again_when_stage_exits(tmp_path, bin_dir):
    proc = _watchdog(tmp_path, bin_dir, "done", MAX_FAST="1")
    assert proc.returncode == 0
    assert "done marker found" in proc.stdout
    assert _sessions(tmp_path / "started") == ["server", "stage"]


def test_watchdog_counts_log_mtime_as_progress(tmp_path, bin_dir):
    proc = _watchdog(tmp_path, bin_dir, "progress", ALIVE_FILE=str(tmp_path / "stage.log"))
    assert proc.returncode == 0
    assert "0 restarts" in proc.stdout


@pytest.mark.skipif(not (shutil.which("tmux") and shutil.which("pkill")), reason="needs tmux and pkill")
def test_watchdog_ends_only_its_own_programs(tmp_path, bin_dir, monkeypatch):
    monkeypatch.delenv("TMUX", raising=False)
    monkeypatch.setenv("TMUX_TMPDIR", str(tmp_path))                                 # a tmux server of this test alone
    _stub(bin_dir, "sleep", "exec /bin/sleep 0.2\n")
    _stub(bin_dir, "stuck", f'trap "" HUP TERM\necho $$ > {tmp_path}/stage.pid\nwhile :; do sleep 1; done\n')
    subprocess.run(["tmux", "new-session", "-d", "-s", "stage", "/bin/sleep 60"], check=True)
    other = _bystander("python -m pusula.train")
    try:
        proc = subprocess.run(
            ["bash", str(SCRIPTS / "gpu_watchdog.sh"), str(tmp_path / "done"), "", "stuck", str(tmp_path / "output")],
            env=dict(os.environ, STALL="0", GRACE="0", MAX_RESTARTS="0"), capture_output=True, text=True, timeout=30)
        assert proc.returncode == 1 and "no progress" in proc.stdout
        assert not _alive(int((tmp_path / "stage.pid").read_text()))
        assert other.poll() is None and subprocess.run(["tmux", "has-session", "-t", "=stage"]).returncode == 0
    finally:
        other.kill()
        other.wait()
        subprocess.run(["tmux", "kill-server"])


def _pipeline(tmp_path, stage, **env):
    scripts = tmp_path / "scripts"
    scripts.mkdir(exist_ok=True)
    pipeline = shutil.copy(SCRIPTS / "pipeline.sh", scripts)
    return subprocess.run(["bash", pipeline, "test", stage], capture_output=True, text=True, timeout=20,
                          env=dict(os.environ, HF_HOME=str(tmp_path / "hf"), D3_DIR=str(tmp_path / "d3"), **env))


def test_pipeline_stops_only_the_vllm_server_it_started(tmp_path, bin_dir):
    _stub(bin_dir, "curl", f'[[ -f {tmp_path}/up ]] || exit 7\necho \'{{"data":[{{"id":"qwen"}}]}}\'\n')
    _stub(bin_dir, "vllm", f'echo $$ > {tmp_path}/own.pid\ntouch {tmp_path}/up\nexec -a "vllm serve" /bin/sleep 60\n')
    _stub(bin_dir, "python", "exit 0\n")
    _stub(bin_dir, "hf", "exit 0\n")
    other = _bystander("vllm serve")
    try:
        assert _pipeline(tmp_path, "generate").returncode == 0
        own = int((tmp_path / "own.pid").read_text())
        assert _alive(own, wait=0.1)
        assert _pipeline(tmp_path, "fetch_d3").returncode == 0
        assert not _alive(own) and other.poll() is None
        (tmp_path / "runs" / "test" / "vllm.pid").write_text(str(os.getpid()))       # the number has a new owner
        (tmp_path / "runs" / "test" / ".done" / "fetch_d3").unlink()
        assert _pipeline(tmp_path, "fetch_d3").returncode == 0
    finally:
        other.kill()
        other.wait()


def test_pipeline_does_not_take_another_server_for_its_own(tmp_path, bin_dir):
    _stub(bin_dir, "curl", 'echo \'{"data":[{"id":"another-model"}]}\'\n')
    _stub(bin_dir, "vllm", "exit 7\n")
    proc = _pipeline(tmp_path, "generate")
    assert proc.returncode == 1 and "exited before becoming ready" in proc.stdout


def test_pipeline_does_not_build_from_a_half_done_teach_stage(tmp_path, bin_dir):
    _stub(bin_dir, "python", f'echo "$*" >> {tmp_path}/calls\n')
    run = tmp_path / "runs" / "test"
    (run / ".done").mkdir(parents=True)
    (run / "labeled.jsonl").write_text("{}\n")
    proc = _pipeline(tmp_path, "build")
    assert proc.returncode == 1 and "teach yarıda" in proc.stdout and not (tmp_path / "calls").exists()
    (run / ".done" / "teach").touch()
    assert _pipeline(tmp_path, "build").returncode == 0 and "labeled.jsonl" in (tmp_path / "calls").read_text()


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
