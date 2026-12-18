"""Recompute reported learning comparisons without downloading the raw scans."""
import sys,csv,json
from pathlib import Path
from statistics import mean
K='1.22'
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'extension/evidence'
def table(f):
    with (root/f).open(encoding='utf8') as file:return list(csv.DictReader(file))
def data(f):return json.loads((root/f).read_bytes())
def t122():
    with (Path(__file__).parent/'reference/tile_evidence.csv').open(encoding='utf8') as f:tiles=list(csv.DictReader(f))
    for k in ['brass','polymer','polymer_broad','wire']:
        target={10*int(t['row'])+int(t['col']) for t in tiles if t['field']==k and int(t['top_five'])}
        assert len(target)==5
        orig=data('actions/'+k+'.json')
        if (root/'permuted').is_dir():orig+=data('permuted/'+k+'.json')
        start={}
        for r in orig+data('axial/'+k+'.json'):
            tr=r['trace'];assert len(tr)==len({x['idx'] for x in tr})==20
            hits=[x['step'] for x in tr if x['idx'] in target]
            assert (hits[2] if len(hits)>=3 else None)==r['b3']
            if r['offset']==0:start[r['arm']]=r['b3']
        assert len(start)==4
        print(k,'queries to third target at recorded start',start)
if __name__=='__main__':t122()
