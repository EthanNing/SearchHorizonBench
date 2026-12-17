"""Fit a fixed-actor adaptation of paired-margin supervision on saved question embeddings."""
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from replay_comparisons import DATA, MEAS, ROOT, arrays, read, rows


def main():
    frame=rows(DATA/'cost_confirmation/semantic_flash_v1_draws.jsonl')
    y,t=arrays(frame)
    reward=y.mean(2)
    utility=reward-.005*t.mean(2)/1000
    difference=utility[:,1]-utility[:,0]
    emb=np.load(MEAS/'question_features.npz',allow_pickle=False)['embeddings'].astype(float)
    split=read(MEAS/'folds.json')
    fold=np.array([split['folds'][v['unit_id']] for v in frame])
    pred={f'margin_{size}':np.full((10,len(frame)),np.nan) for size in [120,1100]}
    for v in split['samples']:
        train=np.array(v['indices'])
        test=np.flatnonzero(fold==v['outer_fold'])
        active=((difference[train]>.10)&(reward[train,1]>0))|((difference[train]<-.10)&(reward[train,0]>0))
        clear=train[active]
        router=LogisticRegression(C=1.,class_weight='balanced',max_iter=500)
        router.fit(emb[clear],difference[clear]>0)
        pred['margin_'+str(v['budget'])][v['repeat'],test]=router.decision_function(emb[test])
    (ROOT/'results').mkdir(exist_ok=True)
    np.savez_compressed(ROOT/'results/margin_refit.npz',**pred)
    reference=np.load(MEAS/'margin.npz',allow_pickle=False)
    for name,values in pred.items():
        if not np.isfinite(values).all():raise ValueError('Incomplete predictions')
        print(name,'maximum absolute score change',np.abs(reference[name]-values).max())


if __name__=='__main__':
    main()
