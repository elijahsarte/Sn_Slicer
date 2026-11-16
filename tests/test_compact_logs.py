import json
import sqlite3
import zlib

import numpy as np

from sn_slicer.audit import json_value
from sn_slicer.config import default_machine, Settings
from sn_slicer.export import job_dict, load_program
from sn_slicer.planner import Plan, Instruction
from sn_slicer.snapshot import StateLog, StateReader, compact_log


_REPEATED_SAMPLES = np.random.default_rng(42).random(128).tolist()


def event(index):
    return {"schema":1, "run_id":"retained-original-run", "sequence": index, "elapsed": index*.001,
            "utc": "2026-11-03T16:00:00.123456+00:00", "stage":"ik_iteration", "level":"DEBUG",
            "message":"Inverse kinematics residual", "context":{"chunk":"chunk-001", "evaluation":"pose_and_collision", "frame":np.eye(4).tolist()},
            "math":{"q":[index*.01,0.,-0.,40.,0.,0.], "residual":[0.]*12, "iteration":index,
                    "samples":_REPEATED_SAMPLES}}


def test_dictionary_delta_encoding_exact_random_access(tmp_path):
    target = tmp_path/"compact.snlog"; writer = StateLog(target)
    for i in range(1,150): writer.append(event(i))
    matrix = np.arange(1200,dtype=np.float64).reshape(400,3)
    writer.set_state("mesh",matrix); writer.close()
    reader = StateReader(target)
    try:
        for i in range(149,0,-7):
            read = reader.event(i)
            assert read == event(i)
            assert np.signbit(read["math"]["q"][2])
        assert np.array_equal(reader.state("mesh"),matrix)
        assert reader.state("current_evaluation")["sequence"] == 149
        # The repeated samples make dictionary compression useful with both
        # zlib and zlib-ng, even when either compresses the short fields well.
        assert reader.db.execute("SELECT count(*) FROM event_records WHERE substr(payload,1,1)=x'44'").fetchone()[0] > 100
    finally: reader.close()


def test_legacy_conversion_preserves_all_rows_and_original(tmp_path):
    original = tmp_path/"old.fflog"; db = sqlite3.connect(original)
    db.executescript("""CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);
    INSERT INTO metadata VALUES('schema','1');
    CREATE TABLE blobs(hash TEXT PRIMARY KEY,data BLOB);
    CREATE TABLE events(sequence INTEGER PRIMARY KEY,elapsed REAL,stage TEXT,level TEXT,message TEXT,payload BLOB);
    CREATE TABLE state(key TEXT PRIMARY KEY,sequence INTEGER,payload BLOB);
    CREATE TABLE instructions(idx INTEGER PRIMARY KEY,sequence INTEGER,payload BLOB);
    CREATE TABLE material(idx INTEGER PRIMARY KEY,sequence INTEGER,payload BLOB);""")
    for i in range(1,100):
        e=event(i); db.execute("INSERT INTO events VALUES(?,?,?,?,?,?)",(i,e["elapsed"],e["stage"],e["level"],e["message"],zlib.compress(json.dumps(e).encode())))
    db.execute("INSERT INTO state VALUES('settings',99,?)",(zlib.compress(b'{"example":true}'),));db.commit();db.close()
    saved=original.read_bytes(); destination=compact_log(original,tmp_path/"new.snlog")
    assert original.read_bytes()==saved
    reader=StateReader(destination)
    try:
        assert reader.event(77)==event(77)
        assert reader.state("settings")=={"example":True}
        assert reader.db.execute("SELECT count(*) FROM events").fetchone()[0]==99
    finally:reader.close()


def test_column_coded_program_roundtrip(tmp_path):
    machine=default_machine()
    plan=Plan(machine.model_dump(),Settings().model_dump(),"example","hash",complete=True)
    for i in range(100):
        plan.instructions.append(Instruction("extrude",[0,0,1,0,0,i*.1],[1,2,3],[0,0,1],.1,.005,"chunk-001",1,"rotary","wall"))
    # This fixture tests the codec with synthetic coordinates, independently
    # of the printer-export gate that requires verified material support.
    target=tmp_path/"output.snjob"
    target.write_text(json.dumps(job_dict(plan)), encoding='utf-8')
    decoded=load_program(target)
    assert decoded.to_dict()==plan.to_dict()
    assert target.stat().st_size < len(json.dumps(plan.to_dict(),indent=2).encode())*.6
