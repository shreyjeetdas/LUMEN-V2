"""Run from the LUMEN root. Python 3.10+, Linux. No external packages for this driver."""
from pathlib import Path
import argparse, json, os, random, shutil, subprocess, tempfile, time, resource

# Independent fictional records. Only the sources enter the index.
cases = [
("Orion Dynamics","staff handbook","Employees qualify for 37 days of annual leave after 19 months of service.","How much vacation does Orion Dynamics offer once an employee qualifies?","37 days","When do Orion Dynamics employees become eligible for the vacation allowance?","19 months"),
("Vela Quay","dispatch sheet","Outbound freight closes at 16:35 on weekdays. Late parcels use dock Q-73.","When is the weekday shipping cutoff at Vela Quay?","16:35","Which dock takes delayed packages at Vela Quay?","Q-73"),
("Mossbridge","archive schedule","Film negatives stay in storage for 43 months. Paper duplicates are discarded after 11 weeks.","How long does Mossbridge keep photographic negatives?","43 months","When does Mossbridge dispose of spare paper copies?","11 weeks"),
("Ember Grove","field journal","The orchard team counted 287 saplings in plot K-18. The second census is due in October.","How many young trees were recorded at Ember Grove?","287","Which month is the next Ember Grove tree count?","October"),
("Cobalt Ridge","equipment manual","The recorder exports readings in batches of 83. A violet light indicates a full buffer.","How many measurements are in one Cobalt Ridge export batch?","83","What does a purple indicator mean on the Cobalt Ridge recorder?","full buffer"),
("Juniper Arc","museum circular","The evening tour admits 26 visitors. Entry requires a pass stamped JA-492.","What is the Juniper Arc evening tour capacity?","26","Which stamp must a Juniper Arc evening ticket carry?","JA-492"),
("Larkhaven","ticket policy","Train vouchers expire after 61 days. Unused vouchers can be exchanged at booth R-28.","How long is a Larkhaven rail coupon valid?","61 days","Where can I swap an unused Larkhaven train voucher?","R-28"),
("Saffron Loop","library rules","Readers can borrow 13 books at a time. Returns after closing go through the east hatch.","How many books may a Saffron Loop reader check out together?","13","Where should I drop off books when Saffron Loop is closed?","east hatch"),
("Kestrel Vale","network notes","Node KV-810 retains telemetry for 74 hours. Export requests go to queue Hazel.","How long is KV-810 telemetry kept?","74 hours","Which queue handles Kestrel Vale's telemetry exports?","Hazel"),
("Opal Delta","studio agreement","The rehearsal room seats 39 people. Key pickup begins at 08:17.","How many people fit in the Opal Delta practice room?","39","When can I collect the Opal Delta studio key?","08:17")]
def build(base,n,seed):
    sources=base/'sources'
    sources.mkdir(parents=True)
    dataset=base/'datasets'
    dataset.mkdir()
    rng=random.Random(seed)
    rows=[]
    names=set()
    def add(title,kind,body):
        name=f"note-{rng.randrange(10**10):010d}.txt"
        assert name not in names
        names.add(name)
        text=f"{title} | {kind}. {body}"
        (sources/name).write_text(text+'\n')
        return dict(file=name,line=1,text=text)
    for i,(title,kind,body,q,a,r,b) in enumerate(cases):
        ev=add(title,kind,body)
        for label,question,ans in [('fact',q,a),('detail',r,b)]:
            rows.append(dict(id=f'q{i}-{label}',split='heldout',category=label,question=question,expected=ans,evidence=[ev]))
    for i in range(n-10):
        j=i%10
        title,kind,body,*_=cases[j]
        # Distinct entities with shared name fragments and overlapping vocabulary.
        head=title.split()[0] if i%3 else rng.choice(['Alder','North','Delta','Cedar','Iris'])
        title=f"{head} {rng.choice(['Union','Heights','Point','Depot','Works','Basin'])} branch {i+100}"
        v,w=rng.sample(range(100,990),2)
        body=[
            f"Employees earn {v%31+1} days of annual leave after {w%24+1} months of service.",
            f"Weekday shipping closes at 15:{v%60:02}. Late parcels use dock B-{w}.",
            f"Film negatives stay in storage for {v} months. Paper duplicates are discarded after {w} weeks.",
            f"Orchard staff counted {v} saplings in plot W-{w}. A second census is due in April.",
            f"The recorder exports readings in batches of {v}. A yellow light indicates a full buffer.",
            f"The evening tour admits {v} visitors. Entry requires a pass stamped JB-{w}.",
            f"Train vouchers expire after {v} days. Unused vouchers can be exchanged at booth C-{w}.",
            f"Readers can borrow {v%12+1} books at a time. Returns after closing go through the south hatch.",
            f"Node KT-{v} retains telemetry for {w} hours. Export requests go to queue Lime.",
            f"The rehearsal room seats {v} people. Key pickup begins at 09:{w%60:02}."
        ][j]
        add(title,kind,body)
    assert len(names)==n and len(rows)==20
    for row in rows:
        e=row['evidence'][0]
        assert row['expected'] in e['text'] == (sources/e['file']).read_text().strip()
    (dataset/'starter.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    return names

CHECK = """
from app.config import ROOT, cfg
for label, revision in [('embedding', cfg.embedding_revision), ('reranker', cfg.reranker_revision)]:
    path = ROOT / 'data/models' / revision / 'model.safetensors'
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f'Missing or empty {label} weights at {path.resolve()}. Check data/models and run make models if needed.')
    print(f'Found {label} weights for {revision[:10]}', flush=True)
"""

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sizes',nargs='+',type=int,default=[10,100])
    p.add_argument('--fixtures-only',action='store_true')
    p.add_argument('--seed',type=int,default=742)
    args=p.parse_args()
    root=Path.cwd()
    py=root/'backend/.venv/bin/python'
    if not args.fixtures_only and not (py.exists() and (root/'backend/app/evaluate.py').exists()):
        p.error('Run from ~/Desktop/LUMEN with backend/.venv installed.')
    out=Path(tempfile.mkdtemp(prefix='lumen-scale-',dir=Path.home()))
    print('Reports:',out,flush=True)
    prev=set()
    for n in sorted(set(args.sizes)):
        if not 10<=n<=10000: p.error('Choose 10 to 10000 documents.')
        dest=out/str(n)
        dest.mkdir()
        with tempfile.TemporaryDirectory(prefix='scale-work-') as temp:
            work=Path(temp)
            ev=work/'evaluation'
            files=build(ev,n,args.seed)
            assert prev<=files
            prev=files
            print(f'{n} sources, 20 fixed answerable queries. Labels verified.',flush=True)
            if args.fixtures_only:
                shutil.copytree(ev,dest/'evaluation')
                continue
            back=work/'backend'
            shutil.copytree(root/'backend/app',back/'app',ignore=shutil.ignore_patterns('__pycache__','.env*'))
            for path in ['data/database','data/documents','data/chroma','.cache','evaluation/results','evaluation/benchmarks']:
                (work/path).mkdir(parents=True,exist_ok=True)
            # LUMEN loads pinned weights relative to app.config.ROOT.
            # Only share models. Keep documents, databases and caches isolated.
            (work/'data/models').symlink_to(root/'data/models',target_is_directory=True)
            for f in ['evaluation/baseline.json','backend/pyproject.toml']:
                if (root/f).is_file(): shutil.copy2(root/f,work/f)
            env={k:os.environ[k] for k in ('PATH','HOME','LANG','LC_ALL') if k in os.environ}
            env.update(CLOUD_PROCESSING_ENABLED='false',LLM_PROVIDER='retrieval',SPLIT='heldout',
                       PYTHONPATH=str(back),HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
            check=subprocess.run([str(py),'-c',CHECK],cwd=back,env=env)
            if check.returncode:
                raise SystemExit('Model preflight failed before indexing.')
            start=time.monotonic()
            with (dest/'run.log').open('w') as log:
                proc=subprocess.Popen([str(py),'-m','app.evaluate','--snapshot'],cwd=back,env=env,stdout=log,stderr=subprocess.STDOUT)
                _,status,usage=os.wait4(proc.pid,0)
                proc.returncode=os.waitstatus_to_exitcode(status)
            stats=dict(documents=n,questions=20,seed=args.seed,exit_code=proc.returncode,
                       whole_run_seconds=round(time.monotonic()-start,3),peak_child_rss_KiB=usage.ru_maxrss)
            (dest/'driver.json').write_text(json.dumps(stats,indent=2))
            shutil.copytree(ev,dest/'evaluation')
            print(stats,flush=True)
            report=dest/'evaluation/benchmarks/heldout.md'
            if not report.exists(): report=dest/'evaluation/results/benchmark_report.md'
            if proc.returncode or not report.exists():
                print((dest/'run.log').read_text(errors='replace')[-1200:])
                raise SystemExit('Check run.log and your local evaluate.py CLI. No score inferred.')
            contents=report.read_text()
            print('\n'.join(x for x in contents.splitlines() if x.startswith(('## ','- Recall','- MRR','- p50','- p95'))))
            if '20 questions' not in contents.lower():
                raise SystemExit('Verify the report used 20 questions before continuing.')
if __name__=='__main__': main()
