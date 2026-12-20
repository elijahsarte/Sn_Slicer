"""Bad child telemetry must not abort planning or hide valid worker profiles."""
import json

import pytest

from sn_slicer.performance import Performance


@pytest.mark.parametrize("raw", [
    "null", "[]", '"pending"', "{",
    '{"status":"complete","wall_s":0.5,"operations":[],"chunks":{}}',
    '{"status":"complete","wall_s":NaN,"operations":{},"chunks":{}}',
    '{"status":"complete","wall_s":0.5,"operations":{"a":{"max_s":1e999}},"chunks":{}}',
])
def test_worker_report_isolation(tmp_path, raw):
    workers = tmp_path / "performance-workers"
    workers.mkdir()
    (workers / "bad.json").write_text(raw)
    other = tmp_path / "isolated_motion" / "valid"
    other.mkdir(parents=True)
    good = dict(status="complete", wall_s=.25, operations={"a": {"calls": 3}}, chunks={})
    (other / "performance.json").write_text(json.dumps(good))
    profile = Performance(tmp_path)
    profile.leave(profile.enter("field.initialize"))
    profile.write()
    data = json.loads(profile.path.read_text())
    assert data["parallel_geometry_reports"] == [
        dict(good, file=str((other / "performance.json").relative_to(tmp_path)))]
    assert data["operations"]["field.initialize"]["calls"] == 1
    assert (workers / "bad.json").read_text() == raw


def test_bad_worker_does_not_terminate_journal_or_block_later_profile(tmp_path):
    from sn_slicer.background_log import BackgroundLog

    workers = tmp_path / "performance-workers"
    workers.mkdir()
    child = workers / "worker.json"
    target = tmp_path / "performance.json"
    writer = BackgroundLog(tmp_path / "session.snlog", tmp_path / "events.jsonl", True)
    try:
        child.write_text("null")
        writer.enqueue(("profile", str(target), {"status": "running"}), barrier=True)
        assert json.loads(target.read_text())["parallel_geometry_reports"] == []
        child.write_text(json.dumps(dict(status="complete", wall_s=1., operations={}, chunks={})))
        writer.enqueue(("profile", str(target), {"status": "complete"}), barrier=True)
        writer.flush()
        assert json.loads(target.read_text())["parallel_geometry_reports"][0]["wall_s"] == 1.
    finally:
        writer.close()
