"""Recover only geometry prepared for the same attachment inputs."""
from dataclasses import replace
import shutil
from zipfile import ZipFile

import numpy as np
import pytest
import trimesh

from sn_slicer.chunks import Chunk
from sn_slicer.config import Settings
from sn_slicer.prepared_cache import PreparedCache


@pytest.fixture
def recovery(tmp_path, monkeypatch):
    monkeypatch.setattr('sn_slicer.prepared_cache.geometry_modules', lambda: [])
    prior, current = tmp_path / 'prior', tmp_path / 'current'
    for path in (prior, current):
        (path / 'prepared').mkdir(parents=True)
    chunk = Chunk('branch', trimesh.creation.box(), np.eye(4), parent='root',
                  substrate=trimesh.creation.box(), classification={'field': True})
    source = prior / 'prepared' / 'branch.snpaths'
    with ZipFile(source, 'w') as archive:
        archive.writestr('count.json', '1')
        archive.writestr('0/meta.json', '{}')
    settings = Settings()
    PreparedCache(settings, prior).record(chunk, source)
    return (PreparedCache(settings, current, prior / 'session.snlog'), chunk, source,
            current / 'prepared' / source.name)


@pytest.mark.parametrize('change', ['role', 'depth', 'after'])
def test_incompatible_attachment_inputs_are_cache_misses(recovery, change):
    cache, chunk, source, target = recovery
    if change == 'role':
        changed = replace(chunk, substrate=None, skin_context=chunk.substrate)
    elif change == 'depth':
        changed = replace(chunk, depth=chunk.depth + 1)
    else:
        changed = replace(chunk, after=('earlier',))
    assert not cache.reuse(changed, target)
    assert not target.exists() and not cache.records
    assert cache.reuse(chunk, target)
    assert target.read_bytes() == source.read_bytes()


def test_changed_copy_never_replaces_verified_destination(recovery, monkeypatch):
    cache, chunk, source, target = recovery
    target.write_bytes(b'existing preparation')
    copy = shutil.copyfile

    def changed(src, dst):
        copy(src, dst)
        with open(dst, 'ab') as stream:
            stream.write(b'changed during copy')

    monkeypatch.setattr(shutil, 'copyfile', changed)
    assert not cache.reuse(chunk, target)
    assert target.read_bytes() == b'existing preparation'
    assert not cache.records
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize('payload', ['null', '[]', '"interrupted"'])
def test_non_mapping_destination_index_can_be_rebuilt(recovery, payload):
    cache, chunk, source, target = recovery
    index = cache.directory / cache.index_name
    index.write_text(payload, encoding='utf-8')
    reopened = PreparedCache(Settings(), cache.directory, cache.source / 'session.snlog')
    assert reopened.reuse(chunk, target)
    assert target.read_bytes() == source.read_bytes()
    assert reopened.records[chunk.id]['sha256'] == cache.file_hash(target)
