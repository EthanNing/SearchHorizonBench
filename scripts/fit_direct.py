"""Refit the local, question-only search-gain predictor from saved training IDs."""
import argparse
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from replay_comparisons import ROOT, MEAS, DATA, read, rows, arrays, weights


class DirectGain(torch.nn.Module):
    def __init__(self, encoder, prior):
        super().__init__()
        self.encoder=AutoModel.from_pretrained(encoder,local_files_only=True)
        self.head=torch.nn.Linear(self.encoder.config.hidden_size,1)
        torch.nn.init.zeros_(self.head.weight)
        torch.nn.init.constant_(self.head.bias,float(np.arctanh(np.clip(prior,-.9999,.9999))))

    def forward(self,inputs):
        hidden=self.encoder(**inputs).last_hidden_state
        mask=inputs['attention_mask'].unsqueeze(-1).to(hidden.dtype)
        pooled=(hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
        return torch.tanh(self.head(torch.nn.functional.normalize(pooled,dim=1))).flatten()


def fit(encoder,repeats):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    source=DATA/'cost_confirmation'
    frame=rows(source/'semantic_flash_v1_draws.jsonl')
    ids=[v['unit_id'] for v in frame]
    text={v['unit_id']:v['input']['question'] for v in rows(source/'semantic_flash_v1_inputs.jsonl')}
    split=read(MEAS/'folds.json')
    fold=np.array([split['folds'][uid] for uid in ids])
    labels=arrays(frame)[0].mean(2)
    gain=labels[:,1]-labels[:,0]
    tokenizer=AutoTokenizer.from_pretrained(encoder,local_files_only=True)
    data=tokenizer([text[uid] for uid in ids],padding=True,return_tensors='pt')
    lengths=data['attention_mask'].sum(1).numpy()
    encoded={k:v.to(device) for k,v in data.items()}
    def batch(indices):
        return {k:v[indices,:int(lengths[indices].max())]for k,v in encoded.items()}
    fitted=np.full((repeats,2,len(ids)),np.nan)
    for spec in split['samples']:
        rep,k=spec['repeat'],spec['outer_fold']
        if rep>=repeats:continue
        train=np.array(spec['indices'])
        held=np.flatnonzero(fold==k)
        w=weights([frame[i] for i in train])
        seed=2026121601+rep*100+k
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        model=DirectGain(encoder,w@gain[train]).to(device)
        opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':3e-5},
                               {'params':model.head.parameters(),'lr':.001}],weight_decay=.01,fused=device=='cuda')
        y=torch.tensor(gain[train],device=device,dtype=torch.float32)
        weight=torch.tensor(w*len(train),device=device,dtype=torch.float32)
        model.train()
        order=rng.permutation(len(train))
        for j in range(0,len(train),8):
            pos=order[j:j+8]
            opt.zero_grad(set_to_none=True)
            loss=((model(batch(train[pos]))-y[pos]).square()*weight[pos]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        model.eval()
        with torch.inference_mode():
            for j in range(0,len(held),64):
                ix=held[j:j+64]
                fitted[rep,[120,1100].index(spec['budget']),ix]=model(batch(ix)).cpu().numpy()
        del model,opt
        print('Finished repeat',rep,'fold',k,'training questions',len(train),flush=True)
    if not np.isfinite(fitted).all():raise ValueError('Missing predictions')
    (ROOT/'results').mkdir(exist_ok=True)
    np.savez_compressed(ROOT/'results/direct_refit.npz',pred=fitted,units=ids,lengths=lengths,budgets=[120,1100])
    reference=np.load(MEAS/'direct_gain.npz',allow_pickle=False)['pred'][:repeats]
    print('Mean absolute prediction difference from the supplied fits',np.abs(fitted-reference).mean())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--encoder',type=Path,required=True)
    parser.add_argument('--repeats',type=int,choices=range(1,11),default=10)
    args=parser.parse_args()
    fit(args.encoder,args.repeats)
