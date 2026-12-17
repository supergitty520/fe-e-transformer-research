"""Descriptive only. Timing profiles, batches and correlations do not change the main test."""
from pathlib import Path
from statistics import fmean,median
import csv, json, gzip
from audit4 import csv_out, quant
from stats4 import ARMS, CONDITIONS
ROOT=Path(__file__).resolve().parent

def projections(folder):
    records=[]
    for path in sorted(folder.glob('batch*.jsonl*')):
        with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as inp:
            head=json.loads(next(inp))
            frames=[json.loads(s) for s in inp if '"event":' in s]
        layout=[(s,c,a) for s in head['seeds'] for c in CONDITIONS for a in ARMS]
        for i,(seed,cond,arm) in enumerate(layout):
            for label,start,end in [('first',36,37),('before',0,128),('stress_window',128,628),('remaining',628,4096)]:
                rows=[f['stats'][i] for f in frames if start<=f['event']<end]
                # Projection on the task gradient before preconditioning, as a fraction of its norm.
                cos=[x[6]/(x[1]*x[4]) for x in rows if x[4]>0]
                require=all(abs(x)<=1.00001 for x in cos)
                if not require:raise ValueError('invalid task cosine')
                records.append(dict(seed=seed,condition=cond,arm=arm,phase=label,events=len(rows),
                    active=len(cos),mean_task_cos=fmean(cos) if cos else None,
                    mean_projection=fmean(r[6]/(r[1]**2) for r in rows),
                    mean_log_ratio=fmean(r[0] for r in rows)))
    return records

def floor_groups(dest):
    with (dest/'by_arm.csv').open() as f:
        panel={(int(r['seed']),r['condition'],r['arm']):r for r in csv.DictReader(f)}
    with (dest/'floor.csv').open() as f:
        omitted=list(csv.DictReader(f))
    results=[]
    for r in omitted:
        s,c=int(r['seed']),r['condition']
        a,b=(panel[s,c,k] for k in ('floor','M'))
        ta,tb=[int(i['T99']) if i['T99'] else None for i in (a,b)]
        o=int(r['first_omission']) if r['first_omission'] else None
        cutoff=min(ta or 4096,tb or 4096)
        phase='never' if o is None else ('before' if o<cutoff else 'already_hit')
        # A switch at zero-based step k is after validation for k updates.
        if phase!='before' and ta!=tb:raise ValueError('unexplained path difference')
        results.append(dict(seed=s,condition=c,first_omission=o,phase=phase,skips=int(r['skips']),
              floor_T99=ta,M_T99=tb,status_change=int(bool(ta))-int(bool(tb)),
              capped_delta=(ta or 4096)-(tb or 4096),different=int(ta!=tb)))
    csv_out(dest/'floor_timing.csv',results)
    report=[]
    for c in CONDITIONS:
        for phase in ('never','already_hit','before'):
            rows=[r for r in results if r['condition']==c and r['phase']==phase]
            report.append(dict(condition=c,phase=phase,n=len(rows),
                  changed=sum(r['different'] for r in rows),
                  only_floor=sum(r['status_change']==1 for r in rows),
                  only_M=sum(r['status_change']==-1 for r in rows),
                  earlier_floor=sum(r['capped_delta']<0 for r in rows),
                  later_floor=sum(r['capped_delta']>0 for r in rows),
                  net_capped_delta=sum(r['capped_delta'] for r in rows)))
    csv_out(dest/'floor_counts.csv',report)


def post_rounding(dest):
    """Summarize FP32 matching, including large relative errors and missed endpoints."""
    with (dest/'post_events.csv').open() as f:
        events=list(csv.DictReader(f))
    with (dest/'post_by_arm.csv').open() as f:
        panel={(int(r['seed']),r['arm']):r for r in csv.DictReader(f)}
    report={}
    for q in (.001,.01):
        bad=[r for r in events if r["max_relative_error"] and float(r["max_relative_error"])>q]
        affected={int(r["seed"]) for r in bad}
        keep=sorted({s for s,a in panel}-affected)
        def before(r,arms):
            return int(r['step']) < min(int(panel[int(r["seed"]),k]['capped']) for k in arms)
        report[str(q)]=dict(count=len(bad),seeds=sorted(affected),
               before_either=sum(before(r,("post_M","post_noise")) for r in bad),
               before_M=sum(before(r,("post_M",)) for r in bad),
               before_noise=sum(before(r,("post_noise",)) for r in bad),
               remaining=len(keep),hits={a:sum(bool(panel[s,a]['T99']) for s in keep)
                     for a in ('post_M','post_noise')})
    with (dest/'rounding.json').open('w') as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write(chr(10))


def tabulate(dest):
    cols=[]
    for kind,pre,pairs in [('main','',[('M','noise'),('M','sign'),('M','GS'),('floor','M')]),
                           ('post','post_',[('post_M','post_noise'),('post_M','post_sign'),('M','GS')])]:
        if not (dest/(pre+'by_arm.csv')).is_file():continue
        with (dest/(pre+'by_arm.csv')).open() as f:
            panel={(int(r['seed']),r['condition'],r['arm']):int(r['T99']) if r['T99'] else 4097 for r in csv.DictReader(f)}
        batches=[r['seeds'] for r in json.loads((dest/(pre+'audit.json')).read_text())['batches']]
        allseeds=sum(batches,[])
        for c in (CONDITIONS if not pre else ['mid']):
            for a,b in pairs:
                for cap in [1536,2048,3072,4096]:
                    for group in [allseeds]+(batches if cap==4096 else []):
                        x=[(panel[s,c,a],panel[s,c,b]) for s in group]
                        diff=[min(i,cap)-min(j,cap) for i,j in x]
                        cols.append(dict(study=kind,condition=c,a=a,b=b,cap=cap,first=group[0],last=group[-1],
                            n=len(x),hit_a=sum(i<=cap for i,j in x),hit_b=sum(j<=cap for i,j in x),
                            both=sum(i<=cap and j<=cap for i,j in x),
                            a_only=sum(i<=cap<j for i,j in x),b_only=sum(j<=cap<i for i,j in x),
                            earlier=sum(d<0 for d in diff),later=sum(d>0 for d in diff),tie=diff.count(0),
                            median_capped_delta=median(diff),mean_capped_delta=fmean(diff)))
    csv_out(dest/'sensitivity.csv',cols)

if __name__=='__main__':
    dest=ROOT/'tables'
    p=projections(ROOT/'logs')
    csv_out(dest/'projections.csv',p)
    groups={}
    for c in CONDITIONS:
        for a in ARMS:
            for phase in ['first','before','stress_window','remaining']:
                rows=[r for r in p if (r['condition'],r['arm'],r['phase'])==(c,a,phase)]
                key='-'.join([c,a,phase])
                groups[key]={k:quant([r[k] for r in rows]) for k in ('mean_task_cos','mean_projection','mean_log_ratio')}
    (dest/'projections.json').write_text(json.dumps(groups,indent=2,allow_nan=False)+'\n')
    tabulate(dest)
    floor_groups(dest)
    if (dest/"post_events.csv").exists():post_rounding(dest)
