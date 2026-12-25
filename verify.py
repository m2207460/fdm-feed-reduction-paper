"""Recalculate the 48 test slices and the additional flow analysis. Python 3."""
import csv
from pathlib import Path
from math import isclose

base = Path(__file__).parent / 'data'

def read(name):
    with (base / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

scores = read('S16_scores.csv')
assert len(scores) == len({(r['sample_id'], r['model'], r['delay_s']) for r in scores}) == 896
assert all(int(r['pred']) == int(float(r['p']) >= .5) for r in scores)
slices = read('T3_test_all_splits.csv')
assert len(slices) == 48
for row in slices:
    model, delay, part = (row[k] for k in ('model','delay_s','split'))
    sample = [r for r in scores if r['model']==model and r['delay_s']==delay
              and part in ('pairs','available',r['region'],'first' if r['step']=='1' else 'later')]
    tn,fp,fn,tp = [sum(2*int(r['y'])+int(r['pred'])==i for r in sample) for i in range(4)]
    pos,neg = [[float(r['p']) for r in sample if r['y']==y] for y in ('1','0')]
    auc = sum((x>y)+.5*(x==y) for x in pos for y in neg)/len(pos)/len(neg)
    measures = dict(n=len(sample),tn=tn,fp=fp,fn=fn,tp=tp,precision=tp/(tp+fp),
                    recall=tp/len(pos),fpr=fp/len(neg),f1=2*tp/(2*tp+fp+fn),
                    balanced_accuracy=(tp/len(pos)+tn/len(neg))/2,auc=auc)
    for k,v in measures.items():
        assert isclose(v,float(row[k]),abs_tol=1e-10),(row,k,v)
    if part=='pairs' and float(delay)==1:
        print(model,measures)
        for flow in ('0','25','50'):
            for region in ('straight','arc'):
                a=[r for r in sample if r['flow_pct']==flow and r['region']==region]
                print(flow,region,'TP / N',sum(int(r['pred']) for r in a),len(a))
print('All 48 slices verified.')

