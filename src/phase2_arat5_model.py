"""Member 4 (Phase 2): AraT5v2 training and label scoring (needs torch + transformers 4.x).

Prediction rule: for each input, compute the log-likelihood of the two allowed
target sequences ("0"+EOS and "1"+EOS) and pick the larger. The output is
therefore always a valid 0/1 label and never depends on free-form generation.
"""

import os
import random
from time import perf_counter

import numpy as np
import torch
from transformers import get_linear_schedule_with_warmup


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_deterministic() -> None:
    """Ask PyTorch for repeatable GPU maths (call before the first CUDA operation).

    warn_only=True: an operation without a deterministic version warns instead of failing.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def trainable_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _batches(n, batch_size, shuffle, generator=None):
    order = torch.randperm(n, generator=generator).tolist() if shuffle else list(range(n))
    for start in range(0, n, batch_size):
        yield order[start:start + batch_size]


def _encode(tokenizer, texts, max_tokens, device):
    # Inputs were already fitted with truncate_context; truncation here is only a safety net.
    return tokenizer(list(texts), max_length=max_tokens, truncation=True,
                     padding=True, return_tensors="pt").to(device)


def weighted_loss(logits, targets, weights):
    """Class-weighted loss: per-row mean token cross-entropy, times the row's class weight, averaged.

    With all weights equal to 1 this equals the model's own (unweighted) loss.
    """
    per_token = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), targets, reduction="none")
    return (weights * per_token.mean(dim=1)).mean()


def train_epoch(model, tokenizer, texts, labels, label_ids, optimizer, scheduler, *,
                batch_size, accumulation, max_tokens, device, generator, class_weights=None,
                row_weights=None):
    """One pass over the training rows. Returns the mean training loss.

    class_weights: None (plain loss) or {0: w0, 1: w1} for a class-weighted loss.
    row_weights: one weight per training row; use instead of class_weights.
    """
    model.train()
    targets = torch.tensor([label_ids[int(y)] for y in labels])
    if class_weights is not None:
        if row_weights is not None:
            raise ValueError("pass class_weights or row_weights, not both")
        row_weights = [class_weights[int(y)] for y in labels]
    if row_weights is not None:
        if len(row_weights) != len(texts):
            raise ValueError("row_weights must have one weight per training row")
        row_weights = torch.tensor(row_weights, dtype=torch.float32)
    total, steps = 0.0, 0
    optimizer.zero_grad()
    batches = list(_batches(len(texts), batch_size, True, generator))
    for step, index in enumerate(batches, start=1):
        batch = _encode(tokenizer, [texts[i] for i in index], max_tokens, device)
        batch_targets = targets[index].to(device)
        out = model(**batch, labels=batch_targets)
        if row_weights is None:
            loss = out.loss
        else:
            loss = weighted_loss(out.logits, batch_targets, row_weights[index].to(device))
        (loss / accumulation).backward()
        total += loss.item()
        steps += 1
        if step % accumulation == 0 or step == len(batches):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
    return total / max(1, steps)


@torch.no_grad()
def label_log_likelihoods(model, tokenizer, texts, label_ids, *, batch_size, max_tokens, device):
    """Return (logp_0, logp_1): log-likelihood of each full label sequence, per row.

    The encoder runs once per batch; the decoder is scored for both labels.
    """
    model.eval()
    scores = {0: [], 1: []}
    for index in _batches(len(texts), batch_size, False):
        batch = _encode(tokenizer, [texts[i] for i in index], max_tokens, device)
        encoded = model.get_encoder()(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
        for label, ids in label_ids.items():
            target = torch.tensor([ids] * len(index), device=device)
            logits = model(encoder_outputs=encoded, attention_mask=batch.attention_mask,
                           labels=target).logits
            logp = torch.log_softmax(logits.float(), dim=-1)
            scores[label].append(logp.gather(-1, target.unsqueeze(-1)).squeeze(-1).sum(-1).cpu().numpy())
    return np.concatenate(scores[0]), np.concatenate(scores[1])


def predict(logp_0, logp_1):
    """Binary predictions and a relevance score (positive means "1" is more likely)."""
    score = logp_1 - logp_0
    return (score > 0).astype(int), score


def gold_nll(logp_0, logp_1, labels):
    """Mean negative log-likelihood of the gold label sequence (lower is better)."""
    labels = np.asarray(labels, dtype=int)
    return float(-np.where(labels == 1, logp_1, logp_0).mean())


def fine_tune(model, tokenizer, texts, labels, label_ids, *, learning_rate, epochs, batch_size,
              accumulation, weight_decay, warmup_ratio, max_tokens, device, seed, class_weights=None,
              row_weights=None, on_epoch_end=None):
    """Fine-tune all weights with AdamW + linear warmup/decay.

    class_weights / row_weights: optional loss weights (see train_epoch).

    on_epoch_end(epoch, train_loss, seconds) is called after every epoch
    (for train/validation scoring and the overfitting check).
    """
    generator = torch.Generator().manual_seed(seed)
    no_decay = ("bias", "layer_norm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
         "weight_decay": weight_decay},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=learning_rate)
    batches_per_epoch = -(-len(texts) // batch_size)
    updates = epochs * -(-batches_per_epoch // accumulation)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(warmup_ratio * updates), updates)
    for epoch in range(1, epochs + 1):
        start = perf_counter()
        loss = train_epoch(model, tokenizer, texts, labels, label_ids, optimizer, scheduler,
                           batch_size=batch_size, accumulation=accumulation, max_tokens=max_tokens,
                           device=device, generator=generator, class_weights=class_weights,
                           row_weights=row_weights)
        if on_epoch_end is not None:
            on_epoch_end(epoch, loss, perf_counter() - start)
    return model
