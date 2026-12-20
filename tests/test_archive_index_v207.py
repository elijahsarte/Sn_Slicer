"""Historical archives must describe exactly the paths read by read_paths."""
from zipfile import ZipFile

import pytest

from sn_slicer.historical_preparation import _copy_verified
from sn_slicer.prepared_cache import PreparedCache


@pytest.mark.parametrize("count, indices, valid", [
    (3, [0, 2], False),
    (2, [0, 2], False),
    (1, [0, 1], False),
    (2, [1, 0], True),
])
def test_verified_path_index(tmp_path, count, indices, valid):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    source = prepared / "branch.snpaths"
    target = tmp_path / source.name
    target.write_bytes(b"existing")
    with ZipFile(source, "w") as archive:
        archive.writestr("count.json", str(count))
        for index in indices:
            archive.writestr(f"{index}/meta.json", "{}")
    entry = dict(key="matching", file=source.name, sha256=PreparedCache.file_hash(source))
    assert _copy_verified(entry, "matching", tmp_path, target, PreparedCache) is valid
    assert target.read_bytes() == (source.read_bytes() if valid else b"existing")
    assert not list(tmp_path.glob("*.pending"))


@pytest.mark.parametrize("preplan, worker, cached, atomic", [
    (True, False, True, True),
    (False, False, True, False),
    (True, False, False, False),
    (False, True, False, True),
])
def test_cache_schedule(preplan, worker, cached, atomic):
    from types import SimpleNamespace
    from sn_slicer.layer_schedule import SiblingScheduler, atomic_chunk_schedule

    planner = SimpleNamespace(
        settings=SimpleNamespace(interleave_siblings=True, schedule_version=2, parallel_slicing=True),
        _parallel_instruction_mode=worker,
        _atomic_chunk_schedule=atomic_chunk_schedule(preplan, worker, {"branch": 1} if cached else {}),
    )
    scheduler = SiblingScheduler(planner, [], None)
    assert scheduler.atomic_chunks is atomic
    assert scheduler.enabled is not atomic
    assert scheduler._partial_parents is not atomic
    assert planner._parallel_instruction_mode is worker
