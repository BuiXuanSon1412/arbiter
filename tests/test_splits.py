"""README section 8.4, leakage; section 7.1, hash check."""

import json

import pytest

from arbiter.logic.splits import LeakageError, load_split, write_split


@pytest.mark.parametrize("phase", ["train", "val"])
def test_test_queries_are_locked_outside_test_phase(tmp_path, phase):
    write_split(tmp_path, "test", [{"id": 1}])
    with pytest.raises(LeakageError):
        load_split(tmp_path, "test", phase=phase)


def test_test_phase_can_load(tmp_path):
    write_split(tmp_path, "test", [{"id": 1}])
    assert load_split(tmp_path, "test", phase="test") == [{"id": 1}]


def test_modified_file_is_rejected(tmp_path):
    write_split(tmp_path, "train", [{"id": 1}])
    (tmp_path / "train.json").write_text(json.dumps([{"id": 2}]))
    with pytest.raises(ValueError, match="SHA-256"):
        load_split(tmp_path, "train", phase="train")


@pytest.mark.parametrize(("name", "phase"), [("tset", "train"), ("train", "debug")])
def test_unknown_names_rejected(tmp_path, name, phase):
    with pytest.raises(ValueError):
        load_split(tmp_path, name, phase=phase)
