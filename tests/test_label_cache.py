"""Cached study labels are reused only when they came from the current labeller version."""

import json

from crta.regime import LABELLER_VERSION, labels_current


def test_labels_from_this_labeller_version_are_current(tmp_path):
    path = tmp_path / "label_quality.json"
    path.write_text(json.dumps({"labeller_version": LABELLER_VERSION}))
    assert labels_current(path)


def test_labels_from_another_version_or_without_a_record_are_stale(tmp_path):
    path = tmp_path / "label_quality.json"
    path.write_text(json.dumps({"labeller_version": "an-older-labeller"}))
    assert not labels_current(path)
    path.write_text(json.dumps({"labeller": "guard_dd"}))
    assert not labels_current(path)
    assert not labels_current(tmp_path / "missing.json")
