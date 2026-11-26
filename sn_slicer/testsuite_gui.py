"""Native Tk test dashboard; subprocess isolation also supports pytest-qt tests."""
from __future__ import annotations
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from datetime import datetime
from collections import defaultdict
from statistics import median
from .testsuite_worker import ROOT

HISTORY = ROOT/'artifacts'/'test_lab'
WORKLOAD = ROOT/'tests'/'fixtures'/'model_workload_v92.json'

def read_events(path):
    if not path or not Path(path).exists(): return []
    events=[]
    with open(path,encoding='utf-8') as f:
        for line in f:
            try: events.append(json.loads(line))
            except json.JSONDecodeError: continue  # a worker may be writing the final line
    return events

def aggregate(events, level='group', selected=None):
    out=defaultdict(lambda: [0,0.,0.])
    for e in events:
        if e.get('event')!='test' or (selected is not None and e['node'] not in selected): continue
        for r in e.get('operations',[]):
            a=out[r[level]]; a[0]+=r['calls']; a[1]+=r['self_s']; a[2]+=r['cumulative_s']
    return out

def results(events): return {r['node']:r for r in events if r.get('event')=='test'}
def meta(events): return next((r for r in events if r.get('event')=='meta'),{})
def same_mode(a,b):
    if not (a and b and meta(a).get('mode')==meta(b).get('mode') and meta(a).get('profile')==meta(b).get('profile')): return False
    if meta(a).get('profile') and meta(a).get('group_schema',1)!=meta(b).get('group_schema',1):return False
    if meta(a).get('mode')=='model':
        aa=next((e for e in a if e['event']=='model_inputs'),{});bb=next((e for e in b if e['event']=='model_inputs'),{})
        return bool(aa and bb and aa.get('input_fingerprint')==bb.get('input_fingerprint'))
    return True
def family(node):
    file=node.split('::')[0]; name=Path(file).stem
    if 'Examples' in Path(file.replace('\\','/')).parts or 'model_geometry' in name: return 'Example-model regression'
    if any(x in name for x in ('edge_case','hollow_shell')): return 'Geometry edge case'
    return 'General / other'

def fmt(x): return f'{x:.6f}' if isinstance(x,float) else str(x)

class Table(ttk.Frame):
    def __init__(self,parent,columns,widths=None,select='extended'):
        super().__init__(parent); self.columns=columns; self.rows=[]
        self.tree=ttk.Treeview(self,columns=columns,show='headings',selectmode=select)
        for i,c in enumerate(columns):
            self.tree.heading(c,text=c,command=lambda c=c:self.sort(c)); self.tree.column(c,width=(widths or [150]*len(columns))[i],minwidth=65,stretch=i==0)
        y=ttk.Scrollbar(self,orient='vertical',command=self.tree.yview); x=ttk.Scrollbar(self,orient='horizontal',command=self.tree.xview)
        self.tree.configure(yscrollcommand=y.set,xscrollcommand=x.set); self.tree.grid(row=0,column=0,sticky='nsew'); y.grid(row=0,column=1,sticky='ns'); x.grid(row=1,column=0,sticky='ew')
        self.rowconfigure(0,weight=1); self.columnconfigure(0,weight=1); self.reverse=False
    def set(self,rows):
        selected={r[0] for r in self.selected()};self.rows=list(rows); self.tree.delete(*self.tree.get_children());
        for i,r in enumerate(self.rows):
            self.tree.insert('','end',iid=str(i),values=[fmt(v) for v in r])
            if r[0] in selected:self.tree.selection_add(str(i))
    def selected(self): return [self.rows[int(i)] for i in self.tree.selection()]
    def sort(self,col):
        i=self.columns.index(col); self.reverse=not self.reverse
        self.set(sorted(self.rows,key=lambda r:(isinstance(r[i],str),r[i]),reverse=self.reverse))
    def export(self):
        p=filedialog.asksaveasfilename(defaultextension='.csv',filetypes=[('CSV','*.csv')]);
        if p:
            with open(p,'w',newline='',encoding='utf-8-sig') as f: w=csv.writer(f); w.writerow(self.columns); w.writerows(self.rows)

class Bars(ttk.Frame):
    def __init__(self,parent):
        super().__init__(parent); self.rows=[]; self.unit=''; self.canvas=tk.Canvas(self,bg='white',highlightthickness=0,height=250); self.canvas.pack(side='left',fill='both',expand=True)
        sc=ttk.Scrollbar(self,command=self.canvas.yview); sc.pack(side='right',fill='y'); self.canvas.config(yscrollcommand=sc.set)
        self.canvas.bind('<Configure>',lambda _:self.draw()); self.canvas.bind('<MouseWheel>',lambda e:self.canvas.yview_scroll(-int(e.delta/120),'units'))
    def set(self,rows,unit): self.rows=list(rows); self.unit=unit; self.draw()
    def draw(self):
        c=self.canvas;c.delete('all'); w=max(c.winfo_width(),400); label=min(320,w*.42); span=max(60,w-label-100)
        c.create_text(12,10,anchor='nw',text=f'{self.unit}   •   current (blue) / baseline (gray)',fill='#334155')
        scale=max([v for _,a,b in self.rows for v in (a,b) if v is not None]+[1e-12]); y=37
        for name,a,b in self.rows:
            c.create_text(8,y+12,anchor='w',text=name if len(name)<48 else name[:22]+'…'+name[-23:],fill='#182637')
            for j,v,color in ((0,a,'#2875b8'),(1,b,'#9ca3af')):
                if v is None: continue
                pos=y+j*15; c.create_rectangle(label,pos,label+span*v/scale,pos+11,fill=color,outline=''); c.create_text(label+span*v/scale+4,pos+5,anchor='w',text=f'{v:,.4g}',fill='#334155')
            y+=35
        c.config(scrollregion=(0,0,w,max(y,250)))

class App:
    def __init__(self,root):
        self.root=root;root.title('Sn Slicer | Test Lab');root.geometry('1350x850');root.minsize(850,550);HISTORY.mkdir(parents=True,exist_ok=True)
        self.proc=None; self.logfile=None; self.active=None; self.mode=None; self.nodes=[]; self.visible=[]; self.marked=set(); self.queue=[]; self.active_events=[]; self.last_count=-1
        self.current=tk.StringVar(); self.baseline=tk.StringVar(); self.status=tk.StringVar(value='Ready — discover tests to begin');self.profile=tk.BooleanVar(value=False);self.repeats=tk.IntVar(value=1)
        bar=ttk.Frame(root,padding=8);bar.pack(fill='x');ttk.Label(bar,text='SN SLICER  /  TEST LAB',font=('Segoe UI',16,'bold')).pack(side='left');ttk.Button(bar,text='Stop',command=self.stop).pack(side='right');ttk.Label(bar,textvariable=self.status).pack(side='right',padx=10)
        self.progress=ttk.Progressbar(root,mode='determinate');self.progress.pack(fill='x',padx=8)
        self.tabs=ttk.Notebook(root);self.tabs.pack(fill='both',expand=True,padx=8,pady=8)
        self.build_tests();self.build_results();self.build_ops();self.build_workload();self.build_history();self.build_log();self.refresh_history();root.protocol('WM_DELETE_WINDOW',self.close);root.after(250,self.poll);root.after(100,self.discover)
    def tab(self,title):
        f=ttk.Frame(self.tabs,padding=8);self.tabs.add(f,text=title);return f
    def build_tests(self):
        f=self.tab('1  Discover & run')
        ttk.Label(f,text='1. Tests are discovered automatically.  2. Run all tests for ordinary timings, or profile all for function timings.  3. Open Results / Operation profiler.',wraplength=1100).pack(anchor='w',pady=(0,8))
        ttk.Label(f,text=f'Project: {ROOT}  |  Python: {sys.executable}',wraplength=1100).pack(anchor='w',pady=(0,5))
        b=ttk.Frame(f);b.pack(fill='x');self.run_buttons=[]
        for label,fn in [('Refresh test list',self.discover),('Run all tests',lambda:self.run(None,False)),('Profile all tests',lambda:self.run(None,True))]:
            button=ttk.Button(b,text=label,command=fn);button.pack(side='left',padx=3);self.run_buttons.append(button)
        ttk.Label(b,text='Repeats:').pack(side='left',padx=(12,0));ttk.Spinbox(b,from_=1,to=50,textvariable=self.repeats,width=4).pack(side='left')
        b=ttk.Frame(f);b.pack(fill='x',pady=5)
        for label,fn in [('Run selected rows',self.run_selected),('Run filtered tests',lambda:self.run(self.visible))]:
            button=ttk.Button(b,text=label,command=fn);button.pack(side='left',padx=3);self.run_buttons.append(button)
        ttk.Checkbutton(b,text='Profile selected / filtered tests',variable=self.profile).pack(side='left',padx=6)
        b=ttk.Frame(f);b.pack(fill='x',pady=6);ttk.Label(b,text='Filter by test name or family:').pack(side='left');self.search=tk.StringVar();ttk.Entry(b,textvariable=self.search,width=42).pack(side='left',padx=6);self.search.trace_add('write',lambda *_:self.filter_nodes());self.nodecount=ttk.Label(b);self.nodecount.pack(side='left')
        self.discovery_notice=tk.StringVar(value='Discovering tests. No tests will run during discovery.')
        ttk.Label(f,textvariable=self.discovery_notice,wraplength=1100).pack(anchor='w',pady=5)
        self.test_table=Table(f,['Test node ID','Family'],[950,180]);self.test_table.pack(fill='both',expand=True)
        ttk.Label(f,text='All tests searches the entire tests/ folder recursively, without requiring a selection. Collection errors and missing dependencies are shown in Diagnostics.').pack(anchor='w',pady=5)
    def selectors(self,f):
        b=ttk.Frame(f);b.pack(fill='x',pady=4);ttk.Label(b,text='Current run').pack(side='left');a=ttk.Combobox(b,textvariable=self.current,state='readonly',width=42);a.pack(side='left',padx=4);ttk.Label(b,text='Baseline').pack(side='left');c=ttk.Combobox(b,textvariable=self.baseline,state='readonly',width=42);c.pack(side='left',padx=4)
        for v in (a,c):v.bind('<<ComboboxSelected>>',lambda _:self.render());self.combos.append(v)
        ttk.Button(b,text='Refresh history',command=self.refresh_history).pack(side='left');return b
    def build_results(self):
        self.combos=[];f=self.tab('2  Results & comparison');self.selectors(f);b=ttk.Frame(f);b.pack(fill='x');self.result_summary=ttk.Label(b);self.result_summary.pack(side='left');ttk.Button(b,text='Export CSV',command=lambda:self.result_table.export()).pack(side='right');ttk.Button(b,text='Details',command=self.detail).pack(side='right')
        self.result_search=tk.StringVar();ttk.Entry(b,textvariable=self.result_search,width=26).pack(side='right');ttk.Label(b,text='Filter:').pack(side='right');self.result_search.trace_add('write',lambda *_:self.render())
        p=ttk.Panedwindow(f,orient='vertical');p.pack(fill='both',expand=True);self.result_table=Table(p,['Test','Status','Total s','Call s','Baseline s','Delta s','Speedup'],[590,100,100,100,100,100,95]);p.add(self.result_table,weight=3);self.result_bars=Bars(p);p.add(self.result_bars,weight=2);self.result_table.tree.bind('<<TreeviewSelect>>',lambda _:self.chart_tests());self.result_table.tree.bind('<Double-1>',lambda _:self.detail())
    def build_ops(self):
        f=self.tab('3  Operation profiler');self.selectors(f);b=ttk.Frame(f);b.pack(fill='x');self.level=tk.StringVar(value='group');self.metric=tk.StringVar(value='self_s');self.op_filter=tk.StringVar();
        for var,vals in [(self.level,['group','module','operation']),(self.metric,['self_s','calls','cumulative_s','seconds_per_call'])]:
            c=ttk.Combobox(b,textvariable=var,values=vals,state='readonly',width=20);c.pack(side='left',padx=4);c.bind('<<ComboboxSelected>>',lambda _:self.render())
        ttk.Label(b,text='Test filter:').pack(side='left');ttk.Entry(b,textvariable=self.op_filter,width=32).pack(side='left');self.op_filter.trace_add('write',lambda *_:self.render());ttk.Button(b,text='Export CSV',command=lambda:self.op_table.export()).pack(side='right')
        self.op_summary=ttk.Label(f,wraplength=1100);self.op_summary.pack(anchor='w');p=ttk.Panedwindow(f,orient='vertical');p.pack(fill='both',expand=True);self.op_table=Table(p,['Operation','Calls','Self s','Cumulative s','Self s/call','Baseline metric','Delta metric'],[500,100,110,110,110,110,110]);p.add(self.op_table,weight=3);self.op_bars=Bars(p);p.add(self.op_bars,weight=2);self.op_table.tree.bind('<<TreeviewSelect>>',lambda _:self.chart_ops())
    def build_workload(self):
        f=self.tab('4  Model workload');b=ttk.Frame(f);b.pack(fill='x');ttk.Button(b,text='Profile a full model…',command=self.profile_model).pack(side='left');ttk.Button(b,text='Export CSV',command=lambda:self.work_table.export()).pack(side='right');self.work_metric=tk.StringVar(value='Plane/triangle hits');c=ttk.Combobox(b,textvariable=self.work_metric,state='readonly',values=['Triangles','Layers','Plane/triangle hits','Path samples proxy','Nominal IK requests','Nominal sweep samples'],width=25);c.pack(side='left',padx=5);c.bind('<<ComboboxSelected>>',lambda _:self.chart_work())
        ttk.Label(f,text='Source-STL workload proxies only: unrotated, unsplit, midpoint planes at 0.4 mm, 2 walls, 2 mm path spacing. Nominal IK = one request per proxy sample; nominal sweep = 3 pose evaluations per 2 mm straight move at 1.5 mm resolution, no rotation/retries. Neither is an actual count or bound. Profile a model to measure actual main-thread Python calls.',wraplength=1050).pack(anchor='w',pady=8)
        p=ttk.Panedwindow(f,orient='vertical');p.pack(fill='both',expand=True);self.work_table=Table(p,['Model','Triangles','Layers','Plane/triangle hits','Path samples proxy','Nominal IK requests','Nominal sweep samples'],[310,105,80,140,140,140,140]);p.add(self.work_table,weight=3);self.work_bars=Bars(p);p.add(self.work_bars,weight=2)
        if WORKLOAD.exists():self.work_table.set([(r['model'],r['triangles'],r['layers'],r['plane_triangle_hits'],r['perimeter_samples_proxy'],r['perimeter_samples_proxy'],3*r['perimeter_samples_proxy']) for r in json.loads(WORKLOAD.read_text())['models']]);self.chart_work()
    def build_history(self):
        f=self.tab('5  History trends');b=ttk.Frame(f);b.pack(fill='x');self.trend_level=tk.StringVar(value='tests');self.trend_metric=tk.StringVar(value='seconds');self.trend_filter=tk.StringVar()
        for var,vals in [(self.trend_level,['tests','group','module','operation']),(self.trend_metric,['seconds','calls','cumulative_s','seconds_per_call'])]:
            c=ttk.Combobox(b,textvariable=var,values=vals,state='readonly',width=20);c.pack(side='left',padx=4)
        ttk.Label(b,text='Name contains:').pack(side='left');ttk.Entry(b,textvariable=self.trend_filter,width=40).pack(side='left');ttk.Button(b,text='Plot saved runs',command=self.render_history).pack(side='left',padx=5);ttk.Button(b,text='Export CSV',command=lambda:self.trend_table.export()).pack(side='right')
        self.trend_summary=ttk.Label(f,wraplength=1100,text='Choose the reference run on Results, then plot matching complete history.');self.trend_summary.pack(anchor='w',pady=6)
        p=ttk.Panedwindow(f,orient='vertical');p.pack(fill='both',expand=True);self.trend_table=Table(p,['Run','Value','Matched tests','Source fingerprint'],[450,150,140,170]);p.add(self.trend_table,weight=2);self.trend_bars=Bars(p);p.add(self.trend_bars,weight=3)
    def render_history(self):
        a=self.get_events(self.current.get());ar=results(a);level=self.trend_level.get();metric=self.trend_metric.get();term=self.trend_filter.get().lower();selected={n for n,r in ar.items() if r['status']=='passed' and (level!='tests' or term in n.lower())}
        if not selected or (level=='tests' and metric!='seconds') or (level!='tests' and not meta(a).get('profile')):
            self.trend_summary.config(text='Select a reference run with passing tests. Test trends use seconds; operation trends require profiled runs.');self.trend_table.set([]);self.trend_bars.set([],'');return
        rows=[]
        for path in sorted(HISTORY.glob('*.jsonl')):
            ev=read_events(path)
            if not same_mode(a,ev) or not any(e['event']=='finish' for e in ev):continue
            rs=results(ev)
            if any(n not in rs or rs[n]['status']!='passed' for n in selected):continue
            if level=='tests':v=sum(rs[n]['seconds'] for n in selected)
            else:
                vals=[x for k,x in aggregate(ev,level,selected).items() if term in k.lower()];calls=sum(x[0] for x in vals);own=sum(x[1] for x in vals);cum=sum(x[2] for x in vals)
                v={'seconds':own,'calls':calls,'cumulative_s':cum,'seconds_per_call':own/calls if calls else 0}[metric]
            rows.append((path.name,v,len(selected),meta(ev).get('source','')))
        self.trend_table.set(rows);self.trend_bars.set([(r[0],r[1],None) for r in rows],metric);values=[r[1] for r in rows]
        self.trend_summary.config(text=f'{len(rows)} comparable completed runs | {len(selected)} passing reference tests | median {median(values):.6g} | min {min(values):.6g} | max {max(values):.6g}' if values else 'No matching complete history. Run the same cases again.')
    def build_log(self):
        f=self.tab('6  Diagnostics');self.log=tk.Text(f,wrap='word',font=('Consolas',10));sc=ttk.Scrollbar(f,command=self.log.yview);self.log.config(yscrollcommand=sc.set);sc.pack(side='right',fill='y');self.log.pack(fill='both',expand=True)
    def filter_nodes(self):
        term=self.search.get().lower();self.visible=[n for n in self.nodes if term in (n+' '+family(n)).lower()];self.test_table.set([(n,family(n)) for n in self.visible]);self.nodecount.config(text=f'{len(self.visible):,} / {len(self.nodes):,}')
    def discover(self):
        if not self.proc:
            self.discovery_notice.set('Discovering tests — no tests are being executed.');self.start('collect')
    def run_selected(self):self.run([r[0] for r in self.test_table.selected()])
    def run(self,selected,profile=None):
        if selected==[]:messagebox.showinfo('No tests','Select or filter tests first.');return
        if self.proc:return
        try:n=int(self.repeats.get());assert 1<=n<=50
        except Exception:messagebox.showerror('Repeats','Enter 1–50.');return
        self.queue=[('run',selected,self.profile.get() if profile is None else profile,[]) for _ in range(n)];self.next_run()
    def next_run(self):
        if self.queue:
            mode,selected,profile,extra=self.queue.pop(0);self.start(mode,selected,profile,extra)
    def start(self,mode,selected=None,profile=False,extra=()):
        if self.proc:return
        stamp=datetime.now().strftime('%Y%m%d-%H%M%S-%f');self.active=HISTORY/f'{stamp}_{mode}{"_profile" if profile else ""}.jsonl';self.mode=mode;self.active_events=[];self.last_count=-1;self.event_offset=0;self.log_offset=0
        cmd=[sys.executable,'-B','-u','-m','sn_slicer.testsuite_worker',mode,'--events',str(self.active)]
        if selected is not None:
            sel=self.active.with_suffix('.selection.json');sel.write_text(json.dumps(selected),encoding='utf-8');cmd+=['--selection',str(sel)]
        if profile:cmd+=['--profile']
        cmd+=list(extra);self.logfile=open(self.active.with_suffix('.log'),'w',encoding='utf-8');kw={'creationflags':subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {'start_new_session':True}
        try:self.proc=subprocess.Popen(cmd,cwd=ROOT,stdout=self.logfile,stderr=subprocess.STDOUT,**kw)
        except OSError as e:self.logfile.close();self.logfile=None;messagebox.showerror('Launch failed',str(e));return
        for button in self.run_buttons:button.state(['disabled'])
        self.status.set(f'{mode}: starting…');self.progress.configure(value=0,maximum=1);self.log.delete('1.0','end')
    def tail_events(self):
        if not self.active.exists():return
        with self.active.open('rb') as f:
            f.seek(self.event_offset)
            while True:
                line=f.readline()
                if not line or not line.endswith(b'\n'):break
                self.event_offset=f.tell()
                try:self.active_events.append(json.loads(line))
                except (ValueError,UnicodeError):continue
    def tail_log(self):
        p=self.active.with_suffix('.log')
        if not p.exists():return
        with p.open('rb') as f:
            f.seek(self.log_offset);data=f.read(100000);self.log_offset=f.tell()
        if data:
            self.log.insert('end',data.decode('utf-8','replace'));self.log.see('end')
            if int(self.log.index('end-1c').split('.')[0])>6000:self.log.delete('1.0','2000.0')
    def poll(self):
        try:
            if self.proc:
                self.tail_events();self.tail_log()
                done=len(results(self.active_events));total=next((len(e['nodes']) for e in self.active_events if e['event']=='collection'),0)
                errors=sum(e['event'] in ('collection_error','worker_error') for e in self.active_events)
                self.progress.configure(maximum=max(1,total),value=done if self.mode!='collect' else total)
                if self.mode=='collect':self.status.set(f'Discovering tests… {total:,} found | {errors} errors')
                else:self.status.set(f'{self.mode}: {done:,} / {total or "?"} completed | {errors} collection errors | {len(self.queue)} queued repeats')
                if self.proc.poll() is not None:
                    self.tail_events();self.tail_log();code=self.proc.returncode;self.proc=None;self.logfile.close();self.logfile=None
                    done=len(results(self.active_events));errors=sum(e['event'] in ('collection_error','worker_error') for e in self.active_events);skips=sum(e['event']=='collection_skip' for e in self.active_events)
                    missing=next((e['missing'] for e in self.active_events if e['event']=='dependency_warning'),[])
                    if self.mode=='collect':
                        self.nodes=next((e['nodes'] for e in self.active_events if e['event']=='collection'),[]);self.filter_nodes()
                        msg=f'{len(self.nodes):,} tests discovered; {errors} collection errors; {skips} modules skipped. Choose Run all tests or Profile all tests.'
                        if not self.nodes:msg='No tests discovered. Open Diagnostics for the error and confirm this Python has the slicer/test dependencies.'
                        if missing:msg+=' Missing dependencies: '+', '.join(missing)+'.'
                        self.discovery_notice.set(msg);self.status.set(f'Discovery finished: {len(self.nodes):,} tests, {errors} errors (exit {code})')
                    else:
                        self.refresh_history();self.current.set(self.active.name);self.render();self.status.set(f'Run ended: {done:,} results, {errors} collection errors (exit {code})')
                        self.tabs.select(1)
                    self.load_log(self.active)
                    for button in self.run_buttons:button.state(['!disabled'])
                    self.next_run()
        finally:self.root.after(400,self.poll)
    def load_log(self,path):
        self.log.delete('1.0','end');p=Path(path).with_suffix('.log')
        events=read_events(path);warnings=[e for e in events if e.get('event') in ('dependency_warning','collection_error','collection_skip','worker_error')]
        for e in warnings:
            self.log.insert('end',e['event']+' '+str(e.get('node',''))+'\n'+e.get('detail','')+'\n'+(', '.join(e.get('missing',[])))+'\n\n')
        if p.exists():
            with p.open('rb') as f:f.seek(max(0,p.stat().st_size-200000));self.log.insert('end',f.read().decode('utf-8','replace'))
    def stop(self):
        self.queue=[]
        if self.proc:
            try:
                if os.name=='nt':subprocess.Popen(['taskkill','/PID',str(self.proc.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
                else:os.killpg(self.proc.pid,signal.SIGTERM)
            except OSError:pass
    def close(self):
        if self.proc and not messagebox.askyesno('Exit','Stop the active test run and close?'):return
        self.stop();self.root.destroy()
    def refresh_history(self):
        names=sorted([p.name for p in HISTORY.glob('*.jsonl') if '_collect' not in p.name],reverse=True)
        for c in self.combos:c['values']=['']+names
        if not self.current.get() and names:self.current.set(names[0])
        self.render()
    def get_events(self,name):return read_events(HISTORY/name) if name else []
    def render(self):
        if not hasattr(self,'op_table'):return
        a=self.active_events if self.proc and self.active and self.current.get()==self.active.name else self.get_events(self.current.get());b=self.get_events(self.baseline.get());self.a=a;self.b=b if same_mode(a,b) else []
        ar=results(a);br=results(self.b);term=self.result_search.get().lower(); rows=[]
        for node in sorted(ar.keys()|br.keys()):
            x=ar.get(node,{});y=br.get(node,{});s=x.get('seconds');old=y.get('seconds');valid=s is not None and old is not None and x.get('status')==y.get('status')=='passed'
            if term not in (node+' '+x.get('status','')).lower():continue
            rows.append((node,x.get('status','not run'),s if s is not None else '',x.get('call_s',''),old if old is not None else '',s-old if valid else '',old/s if valid and s>0 else ''))
        rows.sort(key=lambda r:r[2] if isinstance(r[2],float) else -1,reverse=True);self.result_table.set(rows);self.chart_tests()
        counts=defaultdict(int)
        for r in ar.values():counts[r['status']]+=1
        errors=sum(e['event'] in ('collection_error','worker_error') for e in a);complete=next((e for e in a if e['event']=='finish'),None);mode=meta(a); self.result_summary.config(text=f"{dict(counts)} | collection/worker errors {errors} | {'exit '+str(complete['code']) if complete else 'incomplete'} | {'profiled' if mode.get('profile') else 'unprofiled'} | source {mode.get('source','—')}"+(' | incompatible baseline' if b and not self.b else ''))
        level=self.level.get();f=self.op_filter.get().lower();sa={n for n in ar if f in n.lower()};sb={n for n in br if f in n.lower()};matched={n for n in sa & sb if ar[n]['status']==br[n]['status']=='passed'} if self.b else sa;self.oa=aggregate(a,level,matched);self.ob=aggregate(self.b,level,matched);self.op_table.set(self.operation_rows());self.chart_ops();self.op_summary.config(text='Self time is additive; cumulative time overlaps callees and must not be summed as elapsed time. Profiled counts cover the test call phase in the executing Python thread/process; setup/teardown, native internals and child work are not individually counted. Tests that own a profiler are executed without outer instrumentation. Compare matching workload and mode.'+(f' Comparing {len(matched)} matching passing test IDs only.' if self.b else ''))
    def opvalue(self,v):
        if v is None:return None
        return {'calls':v[0],'self_s':v[1],'cumulative_s':v[2],'seconds_per_call':v[1]/v[0] if v[0] else 0}[self.metric.get()]
    def operation_rows(self):
        rows=[]
        for k in self.oa.keys()|self.ob.keys():
            v=self.oa.get(k);old=self.opvalue(self.ob.get(k));new=self.opvalue(v);v=v or [0,0.,0.];rows.append((k,v[0],v[1],v[2],v[1]/v[0] if v[0] else 0.,old if old is not None else '',new-old if old is not None and new is not None else ''))
        return sorted(rows,key=lambda r:self.opvalue(self.oa.get(r[0])) or 0,reverse=True)
    def chart_tests(self):
        rows=self.result_table.selected() or self.result_table.rows;self.result_bars.set([(r[0],r[2] if isinstance(r[2],(int,float)) else None,r[4] if isinstance(r[4],(int,float)) else None) for r in rows if isinstance(r[2],(int,float)) or isinstance(r[4],(int,float))],'Total test seconds')
    def chart_ops(self):
        if not hasattr(self,'oa'):return
        rows=self.op_table.selected() or self.op_table.rows;self.op_bars.set([(r[0],self.opvalue(self.oa.get(r[0])),self.opvalue(self.ob.get(r[0]))) for r in rows],self.metric.get())
    def chart_work(self):
        i=self.work_table.columns.index(self.work_metric.get());self.work_bars.set([(r[0],r[i],None) for r in sorted(self.work_table.rows,key=lambda r:r[i],reverse=True)],self.work_metric.get())
    def detail(self):
        chosen=self.result_table.selected();
        if not chosen:return
        r=results(self.a).get(chosen[0][0],{});w=tk.Toplevel(self.root);w.title('Test detail');w.geometry('900x600');t=tk.Text(w,wrap='word');t.pack(fill='both',expand=True);t.insert('end',json.dumps(r,indent=2));t.config(state='disabled')
    def profile_model(self):
        if self.proc:return
        model=filedialog.askopenfilename(title='Select a 3D model');
        if not model:return
        if any(p.lower()=='old' for p in Path(model).parts):messagebox.showerror('Excluded','Old is excluded.');return
        machine=filedialog.askopenfilename(title='Machine JSON (Cancel = active/default machine)',filetypes=[('JSON','*.json')]);settings=filedialog.askopenfilename(title='Settings JSON (Cancel = current user settings)',filetypes=[('JSON','*.json')]);extra=['--model',model]
        if machine:extra+=['--machine',machine]
        if settings:extra+=['--settings',settings]
        self.start('model',profile=True,extra=extra)

def main():
    root=tk.Tk();App(root);root.mainloop()
if __name__=='__main__':main()
