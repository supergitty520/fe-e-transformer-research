"""Integrity tests against a local complete first batch. Does not rewrite the original."""
import gzip,json,tempfile,unittest
from pathlib import Path
from audit4 import ingest,ROOT


class Checks(unittest.TestCase):
    def setUp(self):
        self.source=ROOT/'logs/batch000.jsonl.gz'
        if not self.source.exists():self.skipTest('needs a primary log')
        self.content=gzip.decompress(self.source.read_bytes())

    def changed(self,fn,expected):
        frames=[json.loads(line) for line in self.content.splitlines()]
        fn(frames)
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'fixture.jsonl'
            p.write_text('\n'.join(map(json.dumps,frames))+'\n')
            with self.assertRaisesRegex(ValueError,expected):ingest(p)

    def test_reference(self):
        rows,events,floor,summary,series=ingest(self.source)
        self.assertEqual(len(events),len(rows))
        self.assertEqual(len(rows),12*len(summary['seeds']))
        self.assertEqual(len(floor),len(rows)//6)
        self.assertEqual(len(series),len(rows)*128)

    def test_bad_norm(self):
        def wrong(frames):
            record=next(f for f in frames if f.get('event')==144)
            record['stats'][2][4]*=.75
        self.changed(wrong,'norm mismatch')

    def test_bad_training_state(self):
        def broken(frames):next(f for f in frames if 'before' in f)['maximum_gaps'][0]=1e-20
        self.changed(broken,'state gaps')

    def test_truncation(self):
        self.changed(lambda frames:frames.pop(),'end')

    def test_bad_t99(self):
        def swap(frames):
            times=frames[-1]['confirmed']
            times[0]=None if times[0] is not None else 4096
        self.changed(swap,'T99 reconstruction')

    def test_missing_probe(self):
        def remove(frames):
            frames.remove(next(f for f in frames if f.get('event')==144))
        self.changed(remove,'timeline')


class PostChecks(unittest.TestCase):
    def setUp(self):
        self.path=ROOT/'logs_post/batch000.jsonl.gz'
        if not self.path.exists():self.skipTest('needs a post log')

    def test_writes(self):
        rows,events,_,summary,_=ingest(self.path,True)
        self.assertEqual(len(events),len(summary['seeds'])*123)
        self.assertEqual(len(rows),len(summary['seeds'])*6)
        for x in events:
            if x['target']>0:
                self.assertLess(x['max_absolute_error'],1e-6 + 1e-6*x['target'])
                self.assertGreater(x['cos_M'],.999)
                self.assertLess(x['cos_reverse'],-.99)
                self.assertLess(abs(x['cos_noise']),.02)

    def test_schema(self):
        frames=[json.loads(line) for line in gzip.decompress(self.path.read_bytes()).splitlines()]
        frames[0]['arms'][2],frames[0]['arms'][3]=frames[0]['arms'][3],frames[0]['arms'][2]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'post.jsonl'
            p.write_text(chr(10).join(map(json.dumps,frames))+chr(10))
            with self.assertRaisesRegex(ValueError,'layout'):ingest(p,True)


if __name__=='__main__':unittest.main()
