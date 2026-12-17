"""Recompute paired comparisons from saved scorer inputs with no provider calls."""
from itertools import combinations
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from search_horizon.analysis import normalize
from search_horizon.effect_prediction import effect_moments
from search_horizon.io import rows,read,write

DATA=ROOT/'data/forecast_benchmark'
MEAS=ROOT/'measurements'
PRICES=(0.,.001,.005,.01,.02)
PAIRS=np.asarray(list(combinations(range(4),2)))
HELD=np.asarray([[j for j in range(4) if j not in pair] for pair in PAIRS])


def arrays(frame):
    y=np.array([[[0 if v is None else v for v in r['rewards'][a]] for a in ('reuse','new')] for r in frame],float)
    t=np.array([[[v['usage']['total_tokens'] for v in r['reported_resources'][a]] for a in ('reuse','new')] for r in frame],float)
    return y,t


def weights(frame):
    labels=np.array([r['stratum'] for r in frame])
    return np.array([1/(len(set(labels))*sum(labels==g)) for g in labels])


def moment(y):
    return np.array([effect_moments(v[1],v[0])['squared_effect'] for v in y])


def gain_risk(y,f):
    d=y[:,1].mean(1)-y[:,0].mean(1)
    return f**2-2*f*d+moment(y)


def lookup(frame,path):
    z={r['unit_id']:r for r in rows(path)}
    return [z[r['unit_id']] for r in frame]


def assert_close(x,y):
    np.testing.assert_allclose(x,y,rtol=1e-8,atol=1e-8)


def depth(k):
    folder=DATA/'strengthening'
    def read_stage(split):
        return [r for r in rows(folder/f'fresh_{split}_checkpoint{k}_semantic_flash_v1_draws.jsonl') if r['actor_model']=='deepseek-flash']
    test=read_stage('test')
    y,t=arrays(test)
    _,dev_cost=arrays(read_stage('development'))
    extra=np.diff(dev_cost.mean(2),axis=1).mean()
    data=read(MEAS/f'checkpoint{k}_prefix.json')
    fees=np.array([data[r['unit_id']]['fee'] for r in test])
    profiles=read(MEAS/'checkpoints.json')['checkpoint'][str(k)]
    truth=y.mean(2)
    v=moment(y).mean()-np.diff(truth,axis=1).mean()**2
    out={'questions':len(test),'SD_pp':float(100*np.sqrt(v)),'methods':{}}
    for name in ['constant','raw','probability_affine','independent_affine','Table1_public_prefix_refit']:
        if name=='Table1_public_prefix_refit':
            p=np.array([data[row['unit_id']]['p'] for row in test])
        else:
            preds=lookup(test,folder/'baseline_predictions'/f'fresh_test_checkpoint{k}__Flash_probability__{name}.jsonl')
            p=np.array([[r['p_reuse_correct'],r['p_new_correct']] for r in preds])
        f=p[:,1]-p[:,0]
        risk=gain_risk(y,f).mean()
        curve=[]
        for price in PRICES:
            u=truth-price*t.mean(2)/1000
            cost=0 if name=='constant' else fees
            value=(np.where(f>price*extra/1000,u[:,1],u[:,0])-price*cost/1000).mean()
            curve.append(float(100*(value-u.mean(0).max())))
        br=float(((p[:,:,None]-y)**2).mean())
        r2=float(100*(1-risk/v))
        saved=profiles['methods'][name]
        assert_close([br,risk,r2],[saved['Brier'],saved['gain_mse'],saved['gain_R2_pct']])
        np.testing.assert_allclose(curve,saved['utility_pp_vs_best'],atol=1e-6)
        out['methods'][name]=dict(Brier=br,gain_MSE=float(risk),gain_R2_pct=r2,utility_pp=curve)
    return out


def main():
    base=DATA/'cost_confirmation'
    frame=rows(base/'semantic_flash_v1_draws.jsonl')
    y,t=arrays(frame)
    w=weights(frame)
    p=lookup(frame,DATA/'reviewer_revision_v14/predictions/prefix_value.jsonl')
    f=np.array([v['delta'] for v in p])
    fee=np.array([v['inference_API_tokens'] for v in p])
    extra=read(base/'cost_rules.json')['mean_extra_actor_tokens']['target']
    probes=lookup(frame,DATA/'reviewer_refinement_v15/public_probes.jsonl')
    answer=np.array([[normalize(v['answer'] or '') if v['status']=='ok' else '' for v in r['THINK_probes']] for r in probes])
    valid=~np.isin(answer,['','unknown','noanswer'])
    agree=valid[:,PAIRS[:,0]]&(answer[:,PAIRS[:,0]]==answer[:,PAIRS[:,1]])
    charge=t[:,0,PAIRS].sum(2)
    reuse_y=np.where(agree,y[:,0,PAIRS].mean(2),y[:,1].mean(1)[:,None]).mean(1)
    reuse_t=(charge+np.where(agree,0,t[:,1].mean(1)[:,None])).mean(1)
    saved=read(MEAS/'replay.json')
    out={'depth':{str(k):depth(k) for k in (0,1,2)},'reuse':{'accuracy':float(w@reuse_y),'tokens':float(w@reuse_t)}}
    assert_close([w@reuse_y,w@reuse_t],[saved['reuse']['vs_SEARCH'][k][0] for k in ('accuracy','tokens')])
    gain=y[:,1,PAIRS].mean(2)[:,None,:]-y[:,0,PAIRS].mean(2)[:,:,None]
    cost=t[:,1,PAIRS].mean(2)[:,None,:]-t[:,0,PAIRS].mean(2)[:,:,None]
    out['additional_cost_information']={}
    for price in PRICES:
        u=y-price*t/1000
        held=u[:,1,HELD].mean(2)[:,None,:]-u[:,0,HELD].mean(2)[:,:,None]
        contrasts={}
        for name,delta in [('two_draw',gain),('historical_ridge',f[:,None,None])]:
            flip=(delta>price*cost/1000).astype(float)-(delta>price*extra/1000)
            utility=float(100*w@(flip*held).mean((1,2)))
            assert_close(utility,saved['cost_information']['prices'][str(price)][name]['utility_pp'][0])
            contrasts[name]=utility
        out['additional_cost_information'][str(price)]=contrasts
    masks={'standard':np.ones(len(w),bool),'uniform':np.ones(len(w),bool),
           'no4':np.array([not r['stratum'].endswith('musique_4') for r in frame]),
           'disjoint':np.array([r['selection_page_disjoint'] for r in frame])}
    masks['disjoint_uniform']=masks['disjoint']
    cc=read(MEAS/'containment.json')
    endpoints={'equiv':y,'EM':np.array([[r['raw_rewards']['em'][a] for a in ('reuse','new')]for r in frame]),
               'containment':np.array([cc[r['unit_id']]for r in frame])}
    out['slices']={}
    for policy,mask in masks.items():
        sub=[r for r,keep in zip(frame,mask) if keep]
        z=weights(sub) if 'uniform' not in policy else np.full(len(sub),1/len(sub))
        out['slices'][policy]={}
        for name,labels in endpoints.items():
            lab=labels[mask]
            var=z@moment(lab)-(z@(lab[:,1].mean(1)-lab[:,0].mean(1)))**2
            u=lab-.005*t[mask]/1000
            best=np.max(z@u.mean(2))
            paid=np.where(f[mask]>.005*extra/1000,u[:,1].mean(1),u[:,0].mean(1))-.005*fee[mask]/1000
            select=u[:,1,PAIRS].mean(2)[:,None,:]>u[:,0,PAIRS].mean(2)[:,:,None]
            free=np.where(select,u[:,1,HELD].mean(2)[:,None,:],u[:,0,HELD].mean(2)[:,:,None]).mean((1,2))
            values=[100*np.sqrt(var),100*(1-z@gain_risk(lab,f[mask])/var),100*(z@paid-best),100*(z@free-best)]
            keys=['sd_pp','gain_R2_pct','prefix_utility_pp','free_utility_pp']
            assert_close(values,[saved['slices'][policy][name][k][0]for k in keys])
            out['slices'][policy][name]=dict(zip(keys,map(float,values)))
    write(ROOT/'results/comparisons.json',out)
    print('Verified three checkpoints, 15 scoring and weighting combinations, probe reuse, and five prices.')


if __name__=='__main__':
    main()
