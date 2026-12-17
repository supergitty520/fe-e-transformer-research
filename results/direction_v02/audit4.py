"""Audit full JSONL training logs before exporting primary and post-Adam panels."""
from pathlib import Path
from statistics import fmean,median
import argparse, csv, gzip, hashlib, json, math, random
from stats4 import ARMS, CONDITIONS

ROOT=Path(__file__).resolve().parent
POST=("GS","M","post_M","post_noise","post_sign","post_reverse")
PRE_FIELDS="log_M task_norm raw_norm target_norm applied_norm dot_applied_M dot_applied_task clip".split()
POST_FIELDS="log_M_original log_M_post pre_M pre_post target post_M post_noise post_sign post_reverse cos_M cos_noise cos_sign cos_reverse".split()
CAP=4096
def schedule():
    return sorted(t for i in range(41) for t in random.Random(20260806+1000003*i).sample(
        range(max(i*100,1), i*100+100),5)[:3] if t<CAP)


def require(ok, msg):
    if not ok: raise ValueError(msg)


def finite(x):
    if isinstance(x,(list,tuple)): return all(finite(v) for v in x)
    if isinstance(x,dict): return finite(list(x.values()))
    return not isinstance(x,float) or math.isfinite(x)


def csv_out(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def quant(v):
    z=[x for x in v if x is not None]
    return dict(n=len(z),mean=fmean(z),median=median(z),lo=min(z),hi=max(z)) if z else dict(n=0)


def ingest(path,post=False,digest=None):
    data=gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_bytes()
    sha=hashlib.sha256(data).hexdigest()
    require(digest is None or digest==sha,'digest')
    frames=[json.loads(s) for s in data.splitlines()]
    header=frames[0]
    require(finite(frames),'nonfinite')
    conds=('mid',) if post else CONDITIONS
    arms=POST if post else ARMS
    seeds=header['seeds']
    layout=[(s,c,a) for s in seeds for c in conds for a in arms]
    n=len(layout)
    require(seeds and seeds==list(range(seeds[0],seeds[0]+len(seeds))),'seed order')
    require(tuple(header['arms'])==arms and tuple(header['conditions'])==conds,'layout')
    fields=POST_FIELDS if post else PRE_FIELDS
    require(header['events']==fields and header['selected']==schedule(),'schedule or event schema')
    expected=dict(layers=128,width=32,batch=8,length=12,params=1096128,limit=4096,eval_units=768,
                  run='post' if post else 'direction')
    require(all(header[k]==v for k,v in expected.items()),'training configuration')
    src=['scale.py','controls.py','aligned.py']+(['train_post.py','post_controls.py','POST_PLAN.md'] if post else ['train4.py','PLAN.md'])
    require(header['sha256']=={s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in src},'source mismatch')
    require([f['stage'] for f in frames if 'stage' in f]==['warm','captured'],'capture')
    checks=[f for f in frames if 'before' in f]
    require([r['before'] for r in checks]==([36] if post else [36,128])
            and all(r['maximum_gaps']==[0]*4 for r in checks),'state gaps')
    def only(key):
        found=[f for f in frames if key in f]
        require(len(found)==1,key)
        return found[0]
    anchor=only('anchor')['anchor']
    require(len(anchor)==len(seeds) and min(anchor)>0,'initial mass')
    first=only('post_step')
    require(first['post_step']==37 and len(first['norm'])==len(first['cosine_M'])==n,'post state')
    ev=[f for f in frames if 'event' in f]
    require([f['event'] for f in ev]==schedule() and len(ev)==123,'timeline')
    ev_n=len(seeds) if post else n
    require(all(len(f['stats'])==ev_n and all(len(v)==len(fields) for v in f['stats']) for f in ev),'event shape')
    last=frames[-1]
    require(only('end')==last and last['end']==CAP,'unfinished')
    evals=[f for f in frames if 'eval_step' in f]
    require([f['eval_step'] for f in evals]==list(range(32,CAP+1,32)),'evaluation times')
    hold=only('heldout_units')
    require(hold['heldout_units']==12288,'test size')
    for f in evals+[hold]:
        require(len(f['loss'])==len(f['correct'])==n and min(f['loss'])>=0 and
                all(isinstance(i,int) and 0<=i<=f.get('heldout_units',768) for i in f['correct']),'measurements')
    for i in range(0,n,6):
        require(first['norm'][i]==0 and first['norm'][i+1]>0,'first step reference')
        require(all(len(set(evals[0][key][i:i+6]))==1 for key in ['loss','correct']),'initial validation')
        if not post:
            require(all(len({tuple(r[:4]) for r in f['stats'][i:i+6]})==1 for f in ev[:1]),'first M gradient')
            if i%12==0:
                for f in evals[:4]:
                    require(all(f[k][i:i+6]==f[k][i+6:i+12] for k in ('loss','correct')),'clean prefix')
                for f in ev[:3]:
                    require(f['stats'][i:i+6]==f['stats'][i+6:i+12],'condition noise prefix')
        else:
            require(abs(first['norm'][i+2]/first['norm'][i+1]-1)<.001 and
                    first['cosine_M'][i+2]>.999,'initial post M and original M')
    rows=[]; angles=[]; series=[]; times=[]
    for i,(seed,c,a) in enumerate(layout):
        streak=0; t=None
        for f in evals:
            streak=streak+1 if f['correct'][i]>=761 else 0
            if streak==3 and t is None: t=f['eval_step']
        times.append(t)
        m=i-i%6+1
        rows.append(dict(seed=seed,condition=c,arm=a,T99=t,capped=t or CAP,
              heldout_acc=hold['correct'][i]/12288,heldout_loss=hold['loss'][i],
              anchor=anchor[i//(6*len(conds))],first_norm=first['norm'][i],
              first_ratio=first['norm'][i]/first['norm'][m],first_cosine=first['cosine_M'][i] if first['norm'][i]>0 else None))
        if post:continue
        angle=[];err=[];fract=[];skipped=clipped=below=0
        for f in ev:
            z,g,r,target,an,dm,dg,clip=f['stats'][i]
            require(g>0 and min(r,target,an,clip)>=0 and clip<=1 and
                    math.isclose(clip,min(1,.05*g/max(r,1e-12)),rel_tol=5e-6) and
                    math.isclose(target,r*clip,rel_tol=5e-6,abs_tol=1e-21),'target')
            zero=a=='GS' or (a=='floor' and z>=0)
            require(not zero or an==0,'not disabled')
            if zero:
                skipped+=1
            elif target:
                err.append(abs(an/target-1))
                require(err[-1]<1e-5,'pre norm mismatch')
                cos=dm/(r*an)
                require(abs(cos)<=1.00001,'invalid cosine')
                if a in ('M','reverse','floor'):
                    require(abs(cos-(-1 if a=='reverse' else 1))<1e-5,'direction')
                angle.append(cos)
            else:require(an==0,'zero norm')
            clipped+=int(not zero and clip<1)
            below+=int(z<0)
            fract.append(an/g)
        require(a not in ('noise','sign') or len(set(angle))>110,'noise degeneracy')
        angles.append(dict(seed=seed,condition=c,arm=a,events=len(ev),disabled=skipped,
                     clipped=clipped,below=below,mean_ratio=fmean(fract),
                     max_norm_error=max(err,default=0.),mean_cos=fmean(angle) if angle else None,
                     mean_abs_cos=fmean(map(abs,angle)) if angle else None))
    require(times==last['confirmed'],'T99 reconstruction')
    for f in (v for v in frames if 'step' in v):
        require(f['confirmed']==sum(t is not None and t<=f['step'] for t in times),'hit count')
    for f in evals:
        for j in range(n):
            seed,c,a=layout[j]
            series.append((seed,c,a,f['eval_step'],f['loss'][j],f['correct'][j],int(bool(times[j]) and times[j]<=f['eval_step'])))
    floor=[]
    if not post:
        for i in range(0,n,6):
            seed,c,a=layout[i]
            def changed(e):return e['stats'][i+1][0]>=0 and e['stats'][i+1][3]>0
            first_flip=next((e['event'] for e in ev if changed(e)),None)
            end=first_flip if first_flip is not None else CAP
            require(all(e['stats'][i+1]==e['stats'][i+5] for e in ev if e['event']<end),'floor before divergence')
            require(all(e[k][i+1]==e[k][i+5] for e in evals if e['eval_step']<=end for k in ('loss','correct')),'floor prefix')
            floor.append(dict(seed=seed,condition=c,first_omission=first_flip,skips=angles[i+5]['disabled'],
                   same_validations=int(all(e[k][i+1]==e[k][i+5] for e in evals for k in ('loss','correct'))),
                   same_T99=int(times[i+1]==times[i+5]),same_test=int(all(hold[k][i+1]==hold[k][i+5] for k in ('loss','correct')))))
    else:
        for f in ev:
            for seed,row in zip(seeds,f['stats']):
                r=dict(seed=seed,step=f['event'],**dict(zip(fields,row)))
                require(r['target']>=0 and min(row[5:9])>=0,'negative displacement')
                r['max_relative_error']=max(abs(z/r['target']-1) for z in row[5:9]) if r['target']>0 else None
                r['max_absolute_error']=max(abs(z-r['target']) for z in row[5:9])
                require(r['target']>0 or max(row[5:9])==0,'zero radius')
                for idx,k in enumerate(fields[9:13]):
                    if r['target']==0 or row[5+idx]==0:r[k]=None
                angles.append(r)
    audit=dict(file=path.name,sha256=sha,gpu=header['gpu'],torch=header['torch'],cuda=header['cuda'],
               seeds=seeds,events=len(ev),checks=checks,peak_GB=max(v['peak_GB'] for v in frames if 'peak_GB' in v),
               elapsed=last['elapsed'],updates=n*CAP,verified_T99=n)
    return rows,angles,floor,audit,series


def export(folder, dest, post=False, count=None):
    prefix='post_' if post else ''
    manifest=folder/('statuspost.json' if post else 'status4.json')
    status=json.loads(manifest.read_text()) if manifest.is_file() else None
    rows=[]; angles=[]; floors=[]; audits=[]; curves={}
    first=1401 if post else 1101
    for p in sorted(folder.glob('batch*.jsonl*')):
        name=p.name.split('.')[0]
        digest=None if not status else status['done'][name]['sha256']
        records,extra,ff,a,series=ingest(p,post,digest)
        rows+=records;angles+=extra;floors+=ff;audits.append(a)
        for seed,c,arm,t,loss,k,ok in series:
            curves.setdefault((c,arm,t),[]).append((loss,k,ok))
    seeds=[i for a in audits for i in a['seeds']]
    require(seeds and seeds==list(range(first,first+(count or len(seeds)))),'complete seed range')
    if status:require(status['result']==0 and len(status['done'])==len(audits),'manifest count')
    keys=[s*100003+i for s in seeds for i in (*range(CAP),*range(1000000,1000008),*range(2000000,2000016))]
    require(len(set(keys))==len(keys),'data key overlap')
    dest.mkdir(parents=True,exist_ok=True)
    def write(name,values):csv_out(dest/(prefix+name+'.csv'),values)
    write('by_arm',rows); write('events',angles)
    if floors: write('floor',floors)
    write('curves',[dict(condition=c,arm=arm,step=t,n=len(vals),loss=fmean(v[0] for v in vals),
                         acc=fmean(v[1]/768 for v in vals),reached=sum(v[2] for v in vals))
                    for (c,arm,t),vals in curves.items()])
    report=dict(batches=audits,training_count=len(rows),updates=len(rows)*CAP,first={},events={})
    for a in (POST if post else ARMS):
        # Both conditions are identical at the first event. Count each seed once.
        cells=[r for r in rows if r['arm']==a and r['condition']=='mid']
        report['first'][a]={field:quant([r[field] for r in cells]) for field in ('first_norm','first_ratio','first_cosine')}
    if not post:
        for c in CONDITIONS:
            for a in ARMS:
                group=[r for r in angles if r['condition']==c and r['arm']==a]
                z=report['events'][c+'_'+a]={k:sum(r[k] for r in group) for k in ('events','disabled','clipped','below')}
                z.update(max_ratio_error=max(r['max_norm_error'] for r in group),mean_fraction=fmean(r['mean_ratio'] for r in group),
                         abs_cosine=quant([r['mean_abs_cos'] for r in group]))
            group=[r for r in floors if r['condition']==c]
            report[c+'_floor']={key:sum(r[key] for r in group) for key in ('same_validations','same_T99','same_test','skips')}
            report[c+'_floor']['ever_omitted']=sum(r['first_omission'] is not None for r in group)
    else:
        report['events']={k:quant([r[k] for r in angles]) for k in ('max_relative_error','max_absolute_error','target','cos_M','cos_noise','cos_sign','cos_reverse')}
        report['events']['zero']=sum(r['target']==0 for r in angles)
    (dest/(prefix+'audit.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('verified',len(rows),'trajectories',len(audits),'batches')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--post',action='store_true')
    ap.add_argument('--count',type=int)
    ap.add_argument('--logs',type=Path)
    ap.add_argument('--tables',type=Path,default=ROOT/'tables')
    a=ap.parse_args()
    export(a.logs or ROOT/('logs_post' if a.post else 'logs'),a.tables,a.post,a.count or (64 if a.post else 96))
