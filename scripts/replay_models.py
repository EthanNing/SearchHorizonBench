"""Score held-out fits, matched retrieval histories and independent repeat blocks."""
from itertools import combinations
import numpy as np
from replay_comparisons import ROOT, DATA, MEAS, read, rows, write, arrays, weights, moment, lookup, assert_close


def models():
    frame=rows(DATA/'cost_confirmation/semantic_flash_v1_draws.jsonl')
    w=weights(frame)
    reward,tok=arrays(frame)
    y=reward.mean(2)
    t=tok.mean(2)
    u=y-.005*t/1000
    fee=np.array([r['inference_API_tokens'] for r in lookup(frame,DATA/'cost_confirmation/predictions/raw.jsonl')])
    d=y[:,1]-y[:,0]
    theta=moment(reward)
    var=w@theta-(w@d)**2
    meta=read(MEAS/'folds.json')
    ids=[v['unit_id'] for v in frame]
    folds=np.array([meta['folds'][i] for i in ids])
    components=np.array([v['support_component'] for v in frame])
    for sample in meta['samples']:
        train=sample['indices']
        test=folds==sample['outer_fold']
        if len(train)!=sample['budget'] or set(components[train])&set(components[test]):
            raise ValueError('Invalid training sample or shared support component')
    saved=read(MEAS/'models.json')
    direct=np.load(MEAS/'direct_gain.npz',allow_pickle=False)
    if ids!=direct['units'].tolist():raise ValueError('Check prediction identifiers')
    ridge=np.load(MEAS/'ridge.npz',allow_pickle=False)['gain']
    margin=np.load(MEAS/'margin.npz',allow_pickle=False)
    result={}
    for j,size in enumerate(direct['budgets']):
        table=saved['budgets'][str(size)]
        rec={}
        for name,f,over in [('public_ridge',ridge[:,j],fee),('direct',direct['pred'][:,j],0)]:
            risk=w@((f**2-2*f*d+theta).mean(0))
            r2=100*(1-risk/var)
            choice=f>saved['threshold']
            utility=np.where(choice,u[:,1],u[:,0])-.005*over/1000
            diff=100*(w@utility.mean(0)-np.max(w@u))
            assert_close([r2,diff],[table[name]['R2_pct'][0],table[name]['utility_pp'][0]])
            rec[name]={'R2_pct':float(r2),'utility_pp':float(diff)}
        direction=margin[f'margin_{size}']
        choice=np.zeros_like(direction)
        for fold in np.unique(folds):
            idx=np.flatnonzero(folds==fold)
            for rep,v in enumerate(direction):
                cut=np.sort(v[idx])[-(len(idx)//2)]
                tie=v[idx]==cut
                higher=v[idx]>cut
                choice[rep,idx]=higher+tie*((len(idx)//2-higher.sum())/tie.sum())
        rate=choice.mean(0)
        cost=w@(t[:,0]+rate*(t[:,1]-t[:,0]))
        acc=100*w@(y[:,0]+rate*d)
        assert_close([rate.sum(),cost,acc],[table['margin_quota'][k] for k in ('calls_per_1632','tokens','accuracy_pct')])
        rec['margin_quota']={'action_count':int(round(rate.sum())),'tokens':float(cost),'accuracy_pct':float(acc)}
        result[str(size)]=rec
    return result


def ranking():
    data=read(MEAS/'rank_panel.json')
    groups=np.array([r['stratum'] for r in data])
    rng=np.random.default_rng(7614)
    b=np.zeros((10000,len(data)))
    for group in sorted(set(groups)):
        idx=np.flatnonzero(groups==group)
        b[:,idx]=rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),len(b))/len(data)
    y=np.array([r['rewards'] for r in data])
    d=y[:,1]-y[:,0]
    names=sorted(data[0]['forecasts'])
    records={}
    for a,c in combinations(names,2):
        f,g=(np.array([r['forecasts'][name] for r in data]) for name in (a,c))
        def interval(sample):
            z=(f-g)*(f+g-2*sample.mean(1))
            return [float(z.mean()),*np.quantile(b@z,[.025,.975]).tolist()]
        records[a+' vs '+c]={'four':interval(d[:,:4]),'eight':interval(d[:,4:])}
    ref=read(MEAS/'ranking.json')['original_panel']['pairs']
    for k,v in records.items():
        for block in ('four','eight'):assert_close(v[block],ref[k][block])
    return records


def histories():
    frame=read(MEAS/'history_outcomes.json')
    p=np.array([r['predictions'][0] for r in frame])
    y=np.array([r['em_by_depth'][:2] for r in frame])
    avg=y.mean(2)
    brier=(p*p-2*p*avg+avg).mean(1)
    gain=p[:,1]-p[:,0]
    loss=gain**2-2*gain*(avg[:,1]-avg[:,0])+moment(y)
    ref=read(MEAS/'ranking.json')['qwen']
    report={}
    for i,name in enumerate(('Flash','Qwen')):
        if not all(r['source']==name for r in frame[i::2]):raise ValueError('Unexpected history ordering')
        values=[brier[i::2].mean(),loss[i::2].mean()]
        assert_close(values,[ref[m][name][0] for m in ('Brier','gain_MSE')])
        report[name]=dict(zip(('Brier','gain_MSE'),map(float,values)))
    return report


def early():
    records=read(MEAS/'round_costs.json')['test']
    choices=read(MEAS/'utility_scenarios.json')['early_gain']
    y=[]; t=[]
    for k in [1,2]:
        frame=rows(DATA/'strengthening'/f'fresh_test_checkpoint{k}_semantic_flash_v1_draws.jsonl')
        index={r['task_id']:r for r in frame if r['actor_model']=='deepseek-flash'}
        rewards,costs=arrays([index[v['task']]for v in records])
        y.append(rewards[:,0].mean(1))
        t.append(costs[:,0].mean(1)+np.array([sum(r['query_tokens'][:k])for r in records]))
    stop=np.array([choices['predicted_gain'][int(r['max_span_margin']>choices['cut'])]<=.01 for r in records])
    chosen=np.where(stop,t[0],t[1])+np.array([x['reader_tokens']for x in records])
    acc=np.where(stop,y[0],y[1])
    ratio=chosen.mean()/t[1].mean()
    gap=100*(acc-y[1]).mean()
    match=choices['direct_gain_rule']
    assert_close([stop.sum(),ratio,gap],[match['stop'],match['ratio'][0],match['acc_pp'][0]])
    return {'questions':len(records),'stopped':int(stop.sum()),'ratio':float(ratio),'accuracy_delta_pp':float(gap)}


if __name__=='__main__':
    results={'models':models(),'rank_panel':ranking(),'history_replay':histories(),'early_stopping':early()}
    write(ROOT/'results/models.json',results)
    print('Verified held-out models, matched quotas, all 15 repeat comparisons, history replay and two-round stopping.')
