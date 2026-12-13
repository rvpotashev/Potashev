
import argparse, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, ConcatDataset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from model import SmallCNN

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def get_data(root):
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914,0.4822,0.4465),(0.247,0.243,0.261))
    ])
    train = datasets.CIFAR10(root, train=True, download=True, transform=tf)
    test = datasets.CIFAR10(root, train=False, download=True, transform=tf)
    targets = np.asarray(train.targets)
    rng = np.random.default_rng(2026)
    train_ids, val_ids = [], []
    for c in range(10):
        ids = np.where(targets == c)[0].copy()
        rng.shuffle(ids)
        nval = int(round(0.10 * len(ids)))
        val_ids.extend(ids[:nval]); train_ids.extend(ids[nval:])
    return train, test, targets, np.asarray(train_ids), np.asarray(val_ids)

def make_loader(ds, bs, shuffle, workers):
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), drop_last=False)

def eval_model(model, ds, classes, bs, workers, device):
    model.eval(); good = total = 0
    dl = make_loader(ds, bs, False, workers)
    allowed = set(classes)
    masked = [c for c in range(10) if c not in allowed]
    with torch.no_grad():
        for x,y in dl:
            x=x.to(device); y=y.to(device)
            logits=model(x)
            if masked: logits[:, masked] = -1e9
            good += (logits.argmax(1)==y).sum().item(); total += len(y)
    return good / max(total,1)

def train_fixed_steps(model, dataset, optimizer, device, seen, steps, bs, workers,
                      ewc_state=None, ewc_lambda=0):
    dl = make_loader(dataset, bs, True, workers)
    iterator = iter(dl); model.train(); criterion = nn.CrossEntropyLoss()
    losses=[]; masked=[c for c in range(10) if c not in set(seen)]
    for _ in range(steps):
        try: x,y=next(iterator)
        except StopIteration:
            iterator=iter(dl); x,y=next(iterator)
        x=x.to(device); y=y.to(device); optimizer.zero_grad(set_to_none=True)
        logits=model(x)
        if masked: logits[:,masked]=-1e9
        loss=criterion(logits,y)
        if ewc_state is not None and ewc_lambda:
            penalty=0.0
            for p, ref, fisher in ewc_state:
                penalty = penalty + (fisher * (p-ref).pow(2)).sum()
            loss = loss + (ewc_lambda/2.0)*penalty
        loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
    return float(np.mean(losses)) if losses else float('nan')

def fisher_diag(model, dl, device, max_batches):
    model.eval()
    fisher=[torch.zeros_like(p) for p in model.parameters()]
    count=0
    for b,(x,y) in enumerate(dl):
        if b>=max_batches: break
        model.zero_grad(set_to_none=True); x=x.to(device); y=y.to(device)
        nn.functional.cross_entropy(model(x),y).backward()
        for f,p in zip(fisher,model.parameters()):
            if p.grad is not None: f.add_(p.grad.detach().pow(2))
        count += 1
    return [f/max(count,1) for f in fisher]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/full.json')
    args=parser.parse_args()
    cfg=json.load(open(args.config,encoding='utf-8'))
    out=Path(cfg['output_dir']); out.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train,test,targets,train_ids,val_ids=get_data('data')
    bs=int(cfg['batch_size']); workers=int(cfg['num_workers'])
    epochs=int(cfg['epochs']); records=[]; histories=[]
    methods=cfg['methods']
    for seed in cfg['seeds']:
      for order_name,order in cfg['orders'].items():
       for method in methods:
        seed_all(int(seed))
        model=SmallCNN().to(device)
        optimizer=torch.optim.Adam(model.parameters(),lr=float(cfg['learning_rate']),
                                   weight_decay=float(cfg['weight_decay']))
        replay_memory=[]; ewc_state=None; stage_acc=[]; run_start=time.time()
        for stage in range(5):
            new_classes=order[2*stage:2*stage+2]
            seen=order[:2*stage+2]
            new_ids=[int(i) for i in train_ids if targets[i] in new_classes]
            new_ds=Subset(train,new_ids)
            if method=='joint':
                all_ids=[int(i) for i in train_ids if targets[i] in seen]
                train_ds=Subset(train,all_ids)
            elif method.startswith('replay'):
                train_ds=ConcatDataset([new_ds,Subset(train,replay_memory)]) if replay_memory else new_ds
            else:
                train_ds=new_ds
            steps_per_epoch=max(1,int(np.ceil(len(new_ds)/bs)))
            total_steps=steps_per_epoch*epochs
            for ep in range(epochs):
                loss=train_fixed_steps(model,train_ds,optimizer,device,seen,steps_per_epoch,
                    bs,workers,ewc_state,float(method[3:]) if method.startswith('ewc') else 0)
                histories.append(dict(seed=seed,order=order_name,method=method,stage=stage+1,
                    epoch=ep+1,loss=loss,lr=optimizer.param_groups[0]['lr'],
                    optimizer_updates=steps_per_epoch))
            if method.startswith('replay'):
                budget=int(method.replace('replay',''))
                per_class=budget//len(seen); remainder=budget%len(seen)
                replay_memory=[]
                for j,c in enumerate(seen):
                    candidates=np.asarray([i for i in train_ids if targets[i]==c],dtype=int)
                    rng=np.random.default_rng(int(seed)+stage*100+int(c)); rng.shuffle(candidates)
                    take=per_class+(1 if j<remainder else 0)
                    replay_memory.extend(candidates[:take].tolist())
            if method.startswith('ewc'):
                fisher_loader=make_loader(Subset(train,new_ids),bs,False,workers)
                fresh=fisher_diag(model,fisher_loader,device,int(cfg['fisher_batches']))
                if ewc_state is None:
                    ewc_state=[(p,p.detach().clone(),f) for p,f in zip(model.parameters(),fresh)]
                else:
                    ewc_state=[(p,ref,old_f+new_f) for (p,ref,old_f),new_f
                               in zip(ewc_state,fresh)]
            test_ids=[i for i,y in enumerate(test.targets) if y in seen]
            val_stage_ids=[int(i) for i in val_ids if targets[i] in seen]
            test_acc=eval_model(model,Subset(test,test_ids),seen,bs,workers,device)
            val_acc=eval_model(model,Subset(train,val_stage_ids),seen,bs,workers,device)
            stage_acc.append(test_acc)
            records.append(dict(seed=seed,order=order_name,method=method,stage=stage+1,
                classes=' '.join(map(str,seen)),accuracy=test_acc,val_accuracy=val_acc,
                elapsed_sec=time.time()-run_start,memory_examples=len(replay_memory),
                optimizer_updates=total_steps))
            torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                'seed':seed,'order':order_name,'method':method,'stage':stage+1,
                'stage_accuracies':stage_acc},out/f'{method}_{order_name}_seed{seed}_stage{stage+1}.pt')
            print(f'{seed=} {order_name=} {method=} stage={stage+1}/5 test_acc={test_acc:.4f}',flush=True)
    df=pd.DataFrame(records); hist=pd.DataFrame(histories)
    df.to_csv(out/'metrics.csv',index=False); hist.to_csv(out/'training_history.csv',index=False)
    summaries=[]
    for keys,g in df.groupby(['seed','order','method']):
        g=g.sort_values('stage'); vals=g.accuracy.tolist()
        forgetting=float(np.mean([max(vals[:i+1])-vals[i+1] for i in range(len(vals)-1)]))
        summaries.append(dict(seed=keys[0],order=keys[1],method=keys[2],
            average_accuracy=float(np.mean(vals)),final_accuracy=float(vals[-1]),
            forgetting_proxy=forgetting))
    pd.DataFrame(summaries).to_csv(out/'summary.csv',index=False)
    pivot=df.pivot_table(index=['seed','order','method'],columns='stage',values='accuracy')
    pivot.to_csv(out/'accuracy_matrix.csv')
    for (order_name,method),g in df.groupby(['order','method']):
        g=g.sort_values('stage'); plt.plot(g.stage,g.accuracy,marker='o',label=f'{order_name}-{method}')
    plt.xlabel('Stage'); plt.ylabel('Test accuracy'); plt.title('Class-incremental accuracy')
    plt.legend(fontsize=7); plt.grid(True); plt.tight_layout()
    plt.savefig(out/'accuracy_curves.png',dpi=180); plt.close()
    print('done')

if __name__=='__main__': main()
