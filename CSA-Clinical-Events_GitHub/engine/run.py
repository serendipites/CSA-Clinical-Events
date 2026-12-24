import hashlib, math, random
from pathlib import Path
from collections import Counter
import torch

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def device_for(name):
    if name=='auto':
        name='cuda' if torch.cuda.is_available() else 'cpu'
    if name=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('此解释器无法使用 CUDA，请核对 torch 版本或使用 --device cpu')
    if name=='cpu':
        torch.set_num_threads(min(6,torch.get_num_threads()))
    return torch.device(name)


def create_optimizer(model, cfg):
    groups = []
    for is_encoder in (True,False):
        for decay in (True,False):
            parameters = [p for n,p in model.named_parameters() if p.requires_grad
                          and n.startswith('bert.')==is_encoder and (p.ndim>1)==decay]
            if parameters:
                lr = cfg['lr'] if is_encoder else cfg['head_lr']
                groups.append({'params':parameters,'lr':lr,'initial_lr':lr,
                               'group_name':'encoder' if is_encoder else 'task_head',
                               'weight_decay':0.01 if decay else 0.0})
    return torch.optim.AdamW(groups)


def epoch_train(model, data, optimizer, cfg, weights, device, epoch):
    model.train()
    order=list(range(len(data)))
    random.Random(cfg['seed']+epoch).shuffle(order)
    bs=cfg['batch_size']
    num_batches=math.ceil(len(order)/bs)
    totals=Counter()
    for start in range(0,len(order),bs):
        batch=[data[i] for i in order[start:start+bs]]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=cfg['bf16']):
            parts=model.loss(batch,device,weights)
            total=sum(parts.values())
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        optimizer.step()
        for name, value in parts.items():
            totals[name]+=value.detach().item()
        if (start//bs+1)%50==0:
            print(f'epoch {epoch}  batch {start//bs+1}/{num_batches}  loss {total.item():.4f}',flush=True)
    return {name:round(value/num_batches,6) for name,value in totals.items()}
