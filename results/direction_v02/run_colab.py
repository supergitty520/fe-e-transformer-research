"""Reproduce both protocols in an empty workspace, or recheck downloaded logs."""
import argparse, gzip, json, os, subprocess, sys
from pathlib import Path

from audit4 import ingest, export
import stats4
import stats_post

ROOT=Path(__file__).resolve().parent


def train_batch(logs,post,offset,size):
    name=f'batch{offset:03d}'
    raw=logs/(name+'.jsonl')
    dest=logs/(name+'.jsonl.gz')
    if dest.exists():
        _,_,_,audit,_=ingest(dest,post)
        first=(1401 if post else 1101)+offset
        if audit['seeds']!=list(range(first,first+size)):
            raise ValueError('Use a new directory when changing batch size')
        print('Already verified', dest.name,flush=True)
        return
    script='train_post.py' if post else 'train4.py'
    env=dict(os.environ,OFFSET4=str(offset),COUNT4=str(size))
    print(script,offset,size,flush=True)
    with raw.open('x') as fp, subprocess.Popen([sys.executable,'-B','-u',script],
              env=env,stdout=subprocess.PIPE,text=True,cwd=ROOT) as proc:
        for line in proc.stdout:
            fp.write(line)
            r=json.loads(line)
            if 'stage' in r or 'before' in r or 'step' in r:
                print(r,flush=True)
        if proc.wait()!=0: raise RuntimeError('Failed training, partial log kept')
    ingest(raw,post)
    content=raw.read_bytes()
    with dest.open('xb') as out: out.write(gzip.compress(content,compresslevel=4,mtime=0))
    if gzip.decompress(dest.read_bytes())!=content: raise ValueError('Gzip check failed')
    raw.unlink()


def study(post,train,size):
    logs=ROOT/('logs_post' if post else 'logs')
    n=64 if post else 96
    if train:
        if size<1 or n%size: raise ValueError('Choose a batch size dividing seed count')
        logs.mkdir(exist_ok=True)
        for offset in range(0,n,size):train_batch(logs,post,offset,size)
    export(logs,ROOT/'tables',post,n)
    name='post' if post else '4'
    panel=ROOT/'tables'/('post_by_arm.csv' if post else 'by_arm.csv')
    result=(stats_post if post else stats4).run(panel,ROOT/'tables'/('stats_post' if post else 'stats4'),n_seeds=n)
    print(name,'primary:',json.dumps(result['primary'],ensure_ascii=False),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--train',action='store_true',help='Allow fresh training on CUDA')
    ap.add_argument('--study',choices=['main','post','both'],default='both')
    ap.add_argument('--main-size',type=int,default=16)
    ap.add_argument('--post-size',type=int,default=32)
    args=ap.parse_args()
    if args.study!='post':study(False,args.train,args.main_size)
    if args.study!='main':study(True,args.train,args.post_size)
