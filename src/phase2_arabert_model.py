"""Explicit full fine-tuning; sample-weighted gradient accumulation."""
import math, time
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding, get_linear_schedule_with_warmup, set_seed, AutoModelForSequenceClassification

def new_model(name, revision, seed, device, cfg=None):
    cfg = cfg or {}
    set_seed(seed)
    model=AutoModelForSequenceClassification.from_pretrained(name,revision=revision,num_labels=2, **{k: cfg[k] for k in ("hidden_dropout_prob", "classifier_dropout") if k in cfg}).to(device)
    for p in model.parameters(): p.requires_grad_(True)
    if cfg.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable()
    return model

def loader(features, tokenizer, batch, shuffle=False, seed=7):
    return DataLoader(features,batch_size=batch,shuffle=shuffle,generator=torch.Generator().manual_seed(seed),collate_fn=DataCollatorWithPadding(tokenizer))

@torch.no_grad()
def predict(model, features, tokenizer, batch, device):
    model.eval(); probs=[]
    for data in loader(features,tokenizer,batch):
        data.pop('labels')
        probs.extend(model(**{k:v.to(device) for k,v in data.items()}).logits.softmax(-1).cpu().numpy())
    p=np.asarray(probs); return p.argmax(1),p[:,1]

def fit(model, features, tokenizer, cfg, lr, epochs, device, callback=None):
    batches=loader(features,tokenizer,cfg['batch_size'],True,cfg['seed'])
    accum=cfg['accumulation']; steps=math.ceil(len(batches)/accum)*epochs
    decay=[]; no_decay=[]
    for name,p in model.named_parameters():
        (no_decay if name.endswith('bias') or 'LayerNorm.weight' in name else decay).append(p)
    opt=torch.optim.AdamW([{'params':decay,'weight_decay':cfg['weight_decay']},{'params':no_decay,'weight_decay':0}],lr=lr)
    amp = device == "cuda" and cfg.get("precision") == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    sched=get_linear_schedule_with_warmup(opt,int(steps*cfg['warmup_ratio']),steps)
    for epoch in range(1,epochs+1):
        model.train(); opt.zero_grad(); total=0.; count=0; group=0; start=time.perf_counter()
        for i,data in enumerate(batches,1):
            data={k:v.to(device) for k,v in data.items()}; n=len(data['labels'])
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                loss=model(**data).loss
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            scaler.scale(loss*n).backward(); group+=n; count+=n; total+=loss.item()*n
            if i%accum==0 or i==len(batches):
                scaler.unscale_(opt)
                for p in model.parameters():
                    if p.grad is not None: p.grad.div_(group)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); old_scale=scaler.get_scale(); scaler.step(opt); scaler.update()
                if scaler.get_scale() >= old_scale: sched.step()
                opt.zero_grad(); group=0
        if callback: callback(epoch,total/count,time.perf_counter()-start)
