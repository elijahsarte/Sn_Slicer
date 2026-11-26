"""Build an offline HTML report for every recorded performance.json in a ZIP or runs directory."""
import argparse
import html
import json
import math
from pathlib import Path
from zipfile import ZipFile


def esc(value):
    return html.escape(str(value))


def fmt(value):
    if isinstance(value, int): return f'{value:,}'
    if isinstance(value, float): return f'{value:,.6g}'
    return '—' if value is None else esc(value)


def bars(rows, key, title, *, log=False):
    items = [(str(n), d.get(key)) for n, d in rows.items() if isinstance(d, dict) and isinstance(d.get(key), (int, float)) and math.isfinite(d[key]) and d[key] >= 0]
    if not items: return ''
    items.sort(key=lambda pair: pair[1], reverse=True)
    scale = (lambda x: math.log10(1+x)) if log else (lambda x: x)
    top = max(scale(v) for _, v in items) or 1
    return f'<h4>{esc(title)}'+ (' (log scale)' if log else '')+'</h4>'+''.join(f'<div class="barrow"><span>{esc(n)}</span><div class="track"><div class="bar" style="width:{100*scale(v)/top:.5f}%"></div></div><b>{fmt(v)}</b></div>' for n,v in items)


def measurements(rows):
    if not isinstance(rows,dict) or not rows: return '<p>No recorded measurements.</p>'
    keys=list(dict.fromkeys(k for d in rows.values() if isinstance(d,dict) for k in d if not isinstance(d[k],(dict,list))))
    out=''.join([bars(rows,'exclusive_s','Exclusive seconds'),bars(rows,'calls','Invocation counts',log=True),bars(rows,'inclusive_s','Inclusive seconds (overlapping)'),bars(rows,'mean_s','Mean seconds per call',log=True),bars(rows,'max_s','Maximum seconds per call'),bars(rows,'exclusive_percent_of_run_wall','Exclusive percent of reported wall time')])
    out+='<details><summary>All recorded scalar metrics</summary><div class="scroll"><table><thead><tr><th>Operation</th>'+''.join(f'<th>{esc(k)}</th>' for k in keys)+'</tr></thead><tbody>'
    for name,d in rows.items():
        if isinstance(d,dict): out+='<tr><td>'+esc(name)+'</td>'+''.join(f'<td>{fmt(d.get(k))}</td>' for k in keys)+'</tr>'
    return out+'</tbody></table></div></details>'


def nested(rows):
    if not isinstance(rows,dict): return ''
    totals={name:{'exclusive_s':sum(d.get('exclusive_s',0) for d in ops.values() if isinstance(d,dict)),'calls':sum(d.get('calls',0) for d in ops.values() if isinstance(d,dict))} for name,ops in rows.items() if isinstance(ops,dict)}
    return bars(totals,'exclusive_s','Exclusive seconds by location')+bars(totals,'calls','Invocations by location',log=True)+''.join(f'<details><summary>{esc(name)}</summary>{measurements(ops)}</details>' for name,ops in rows.items())


def profile(name,p):
    result=f'<section><h2>{esc(name)}</h2><p>Revision <b>{esc(p.get("algorithm_revision","unknown"))}</b> · {esc(p.get("status","unknown"))} · wall <b>{fmt(p.get("wall_s"))} s</b></p><p>{esc(p.get("scope",""))}</p>'
    for key,title,fn in [('groups','Subsystems',measurements),('operations','Functions / operations',measurements),('chunks','Chunk profiles',nested),('layers','Layer profiles',nested)]:
        result+=f'<details {"open" if key in ("groups","operations") else ""}><summary>{title}</summary>{fn(p.get(key,{}))}</details>'
    numeric=p.get('parallel_numeric_completed',{})
    if isinstance(numeric,dict): result+=f'<details><summary>Parallel numerical workers — separate overlapping time</summary><p>Seeds: {fmt(numeric.get("seed_tasks"))}; summed worker wall: {fmt(numeric.get("summed_worker_wall_s"))} s</p>{measurements(numeric.get("operations",{}))}</details>'
    reports=p.get('parallel_geometry_reports',[])
    if isinstance(reports,list):
        result+='<details><summary>Embedded geometry-worker reports — may duplicate separate profile files</summary>'
        for i,d in enumerate(reports):
            if isinstance(d,dict): result+=f'<details><summary>{esc(d.get("file",i))} · {esc(d.get("status",""))} · {fmt(d.get("wall_s"))} s</summary>{measurements(d.get("operations",{}))}</details>'
        result+='</details>'
    cache=p.get('cache_statistics',{})
    if isinstance(cache,dict): result+='<details><summary>Cache statistics</summary>'+bars(cache,'hits','Cache hits',log=True)+bars(cache,'misses','Cache misses',log=True)+measurements(cache)+'</details>'
    storage=p.get('logging_storage',{})
    if isinstance(storage,dict) and storage:
        result+='<details open><summary>Logging storage (overlapping timings; do not add)</summary>'+bars({k:{'value':v} for k,v in storage.items() if k.endswith('_s')},'value','Seconds')+bars({k:{'value':v} for k,v in storage.items() if k.endswith(('_count','_events','_operations','_batches'))},'value','Counts',log=True)+bars({k:{'value':v} for k,v in storage.items() if 'bytes' in k or 'byte_limit' in k},'value','Bytes',log=True)+'</details>'
    return result+'<details><summary>Complete original JSON (including all additional fields)</summary><pre>'+esc(json.dumps(p,indent=2,ensure_ascii=False))+'</pre></details></section>'


def read_profiles(source):
    if source.is_file():
        with ZipFile(source) as z:
            for n in sorted(z.namelist()):
                parts=Path(n.replace('\\','/')).parts
                if parts and (parts[-1].lower()=='performance.json' or ('performance-workers' in parts and parts[-1].endswith('.json'))) and 'runs' in parts and 'Old' not in parts:
                    yield n,json.loads(z.read(n))
    else:
        for f in sorted(set(source.rglob('performance.json')) | set(source.rglob('performance-workers/*.json'))):
            if 'Old' not in f.relative_to(source).parts: yield str(f.relative_to(source)),json.loads(f.read_text(encoding='utf-8-sig'))


def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('source',type=Path);a.add_argument('output',type=Path);a.add_argument('--label',default='Recorded profiles');args=a.parse_args()
    entries=list(read_profiles(args.source));
    if not entries: raise SystemExit('No recorded performance.json files found')
    css='body{font:15px system-ui,sans-serif;color:#172033;background:#f3f5f8;margin:0;padding:24px}main{max-width:1120px;margin:auto}section{background:white;padding:20px;margin:20px 0;border:1px solid #d7dce4;border-radius:12px}summary{font-weight:650;cursor:pointer;padding:8px 0}details{margin:12px 0}h2{overflow-wrap:anywhere;font-size:19px}h4{margin:18px 0 6px}.barrow{display:grid;grid-template-columns:minmax(130px,2fr) minmax(60px,3fr) minmax(60px,1fr);gap:8px;align-items:center;margin:4px 0;font-size:12px}.barrow span{overflow-wrap:anywhere}.barrow b{text-align:right;font-variant-numeric:tabular-nums}.track{background:#e6ebf2;border-radius:3px;height:12px}.bar{background:#2864aa;height:100%;border-radius:3px}table{border-collapse:collapse;font-size:12px}th,td{padding:6px;border:1px solid #dde2e8;text-align:right}td:first-child,th:first-child{text-align:left}.scroll,pre{overflow:auto}pre{max-height:600px;background:#f3f5f8;padding:10px}p{line-height:1.5}'
    body=f'<h1>{esc(args.label)}</h1><p>Source: {esc(args.source.name)}. {len(entries)} standalone profiling files. Worker records can overlap the owner and embedded reports; do not sum these times. All graphs use reported values, not estimates.</p>'
    body+=bars({n:{'wall_s':p.get('wall_s')} for n,p in entries},'wall_s','Recorded wall seconds (independent profiles)')
    body+=''.join(profile(n,p) for n,p in entries)
    args.output.write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(args.label)}</title><style>{css}</style><main>{body}</main></html>',encoding='utf-8')
    print(f'{len(entries)} profiles: {args.output}')

if __name__=='__main__': main()
