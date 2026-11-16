"""Print compact live/final slicer status from the terminal (read-only)."""
from pathlib import Path
import argparse,json,sys,sqlite3
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sn_slicer.geometry import allowed_path
from sn_slicer.snapshot import StateReader

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run');p.add_argument('--search',action='store_true',help='Summarize the latest source-segment search');args=p.parse_args()
    path=allowed_path(args.run)
    if path.is_dir():path=path/'session.snlog'
    try:
        reader=StateReader(path,recover=True)
    except sqlite3.OperationalError as exc:
        if 'locked' not in str(exc).lower():raise
        print(json.dumps({'run':str(path.parent),'status':'writer busy committing; retry this command shortly'}))
        return
    try:
        row=reader.db.execute('SELECT sequence,elapsed,stage,message,context_id FROM events ORDER BY sequence DESC LIMIT 1').fetchone()
        context=reader.db.execute('SELECT payload FROM contexts WHERE id=?',(row[4],)).fetchone()
        data={'run':str(path.parent),'event':row[0],'elapsed_seconds':row[1],'stage':row[2],
              'message':row[3],'context':reader.unpack(context[0],arrays=False) if context else {},
              'instructions':reader.db.execute('SELECT count(*) FROM instructions').fetchone()[0]}
        if args.search:
            first=reader.db.execute("SELECT sequence FROM events WHERE stage='segment_begin' ORDER BY sequence DESC LIMIT 1").fetchone()
            if first:
                data['search_stages']=dict(reader.db.execute('SELECT stage,count(*) FROM events WHERE sequence>=? GROUP BY stage',(first[0],)).fetchall())
                data['search_examples']={}
                for stage in ('normal_clearance_candidate','deposition_endpoint_rejected','motion_support_rejected','interpolation','collision','deferred_subdivision'):
                    seqs=reader.db.execute('SELECT sequence FROM events WHERE stage=? AND sequence>=? ORDER BY sequence DESC LIMIT 2',(stage,first[0])).fetchall()
                    data['search_examples'][stage]=[reader.event(seq)['data'] for seq, in seqs if 'data' in reader.event(seq)]
    finally:reader.close()
    failure=path.parent/'failure.json'
    if failure.exists():
        info=json.loads(failure.read_text(encoding='utf-8'))
        data['failure']={key:info.get(key) for key in ('code','error','context','details')}
    print(json.dumps(data,indent=2),flush=True)

if __name__=='__main__':main()
