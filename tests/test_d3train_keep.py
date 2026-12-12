"""Every checkpoint kept as its own folder (12 Dec 2026): complete or absent, never overwritten."""
import json

import pytest

from pusula.d3train import keep_copy, main


class _Decider:
    def __init__(self, fail=False):
        self.fail = fail
        self.saves = 0

    def save_adapter(self, path, meta=None):
        path.mkdir(parents=True, exist_ok=True)
        (path / "readout.safetensors").write_bytes(b"w")
        if self.fail:
            raise RuntimeError("disk full")
        (path / "pusula_d3.json").write_text(json.dumps(meta))
        self.saves += 1


def test_keep_copy_writes_named_complete_folder(tmp_path):
    d = _Decider()
    out = keep_copy(d, tmp_path / "keep", 25)
    assert out == tmp_path / "keep" / "adim_00025"
    assert json.loads((out / "pusula_d3.json").read_text()) == {"step": 25}
    assert not (tmp_path / "keep" / "adim_00025.tmp").exists()


def test_keep_copy_never_overwrites(tmp_path):
    d = _Decider()
    keep_copy(d, tmp_path, 50)
    (tmp_path / "adim_00050" / "pusula_d3.json").write_text("first")
    assert keep_copy(d, tmp_path, 50) is None
    assert (tmp_path / "adim_00050" / "pusula_d3.json").read_text() == "first"
    assert d.saves == 1


def test_keep_copy_cut_save_leaves_only_tmp(tmp_path):
    with pytest.raises(RuntimeError):
        keep_copy(_Decider(fail=True), tmp_path, 75)
    assert not (tmp_path / "adim_00075").exists()
    out = keep_copy(_Decider(), tmp_path, 75)  # a resumed run replaces the half-written .tmp
    assert (out / "pusula_d3.json").exists() and not (tmp_path / "adim_00075.tmp").exists()


def test_keep_dir_and_warmup_options_parse(monkeypatch):
    seen = {}
    monkeypatch.setattr("pusula.d3train.train", lambda a: seen.update(keep=a.keep_dir, warm=a.warmup_frac))
    main(["train", "--d3", "x", "--data", "y", "--out", "z", "--keep-dir", "k", "--warmup-frac", "0.1"])
    assert seen == {"keep": "k", "warm": 0.1}
    main(["train", "--d3", "x", "--data", "y", "--out", "z"])
    assert seen == {"keep": None, "warm": 0.03}  # defaults: no copies, the earlier 3 % warm-up
