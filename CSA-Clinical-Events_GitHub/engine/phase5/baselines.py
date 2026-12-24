"""Independent PyTorch adaptations of CasRel and GPLinker (DuIE triples) to CHIP-CDEE."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from decode_v4 import candidates
from model import GlobalPointer, pack, span_loss


class Extractor(nn.Module):
    def __init__(self, bert):
        super().__init__()
        self.bert = bert
        self.dropout = nn.Dropout(0.1)
        self.state = nn.Linear(bert.config.hidden_size * 2, 3)

    def encode(self, ids, mask):
        return self.dropout(self.bert(input_ids=ids, attention_mask=mask).last_hidden_state)

    def states(self, h, cores):
        left, r = torch.tensor(cores, device=h.device).T
        return self.state(torch.cat((h[left], h[r]), -1)).float()

    def state_loss(self, h, windows):
        logits, labels = [], []
        for i, w in enumerate(windows):
            valid = [c for c in w.cores if w.cores[c] >= 0]
            if valid:
                logits.append(self.states(h[i], valid))
                labels.extend(w.cores[c] for c in valid)
        if not logits:
            return h.new_zeros(())
        return F.cross_entropy(torch.cat(logits), torch.tensor(labels, device=h.device))


class EfficientPointer(GlobalPointer):
    """Shared dot product with predicate-specific start and end biases."""

    def __init__(self, hidden, entity=False):
        super().__init__(hidden, 1, 64, use_rope=entity, triangular=entity)
        self.bias = nn.Linear(128, 4)

    def forward(self, h, valid):
        z = self.dense(h)
        q, k = z[..., ::2], z[..., 1::2]
        if self.use_rope:
            phase = torch.arange(h.shape[1], device=h.device)[:, None] * self.freq
            q, k = self.rotate(q, phase), self.rotate(k, phase)
        scores = (q @ k.transpose(1, 2)).float() / math.sqrt(self.head_size)
        b = self.bias(z).float().transpose(1, 2) * 0.5
        scores = scores[:, None] + b[:, ::2, None, :] + b[:, 1::2, :, None]
        allowed = valid[:, :, None] & valid[:, None, :]
        if self.triangular:
            allowed = allowed.triu()
        return scores.masked_fill(~allowed[:, None], -1e9)


class GPLinker(Extractor):
    def __init__(self, bert):
        super().__init__(bert)
        h = bert.config.hidden_size
        self.entity = EfficientPointer(h, True)
        self.head = EfficientPointer(h)
        self.tail = EfficientPointer(h)

    def forward(self, ids, mask, valid):
        h = self.encode(ids, mask)
        return h, self.entity(h, valid), self.head(h, valid), self.tail(h, valid)

    def loss(self, windows, device, state_weights=None):
        h, ent, head, tail = self(*pack(windows, device, self.bert.config.pad_token_id))
        y, a, b, ignore, skip_a, skip_b = [torch.zeros(ent.shape, dtype=torch.bool) for _ in range(6)]
        for i, w in enumerate(windows):
            for left, r in w.cores:
                y[i, 0, left, r] = True
            for left, r in w.ignored:
                ignore[i, 0, left, r] = True
            for _, left, r in w.attrs:
                y[i, 1, left, r] = True
            for core, (role, left, r) in w.edges:
                if core not in w.uncertain_links:
                    a[i, role, core[0], left] = True
                    b[i, role, core[1], r] = True
            for cl, cr in w.uncertain_links:
                for role, left, r in w.attrs:
                    skip_a[i, role, cl, left] = True
                    skip_b[i, role, cr, r] = True
        return {
            "entity": span_loss(ent.masked_fill(ignore.to(device), -1e9), y.to(device)),
            "head": span_loss(head.masked_fill((skip_a & ~a).to(device), -1e9), a.to(device)),
            "tail": span_loss(tail.masked_fill((skip_b & ~b).to(device), -1e9), b.to(device)),
            "state": self.state_loss(h, windows),
        }

    def decode(self, h, valid, tensors, i):
        ent, head, tail = tensors
        cores = candidates(ent[i, 0], 0, 64)
        if not cores:
            return [], [], [], set()
        objects = candidates(ent[i, 1], 0, 128)
        attrs, pairs = [], set()
        if objects:
            cl, cr = torch.tensor(cores, device=h.device).T
            ol, orr = torch.tensor(objects, device=h.device).T
            links = (head[i][:, cl[:, None], ol] > 0) & (tail[i][:, cr[:, None], orr] > 0)
            idx = {}
            for role, j, k in links.nonzero().tolist():
                attr = (role, *objects[k])
                if attr not in idx:
                    idx[attr] = len(attrs)
                    attrs.append(attr)
                pairs.add((j, idx[attr]))
        return cores, attrs, self.states(h, cores).argmax(-1).tolist(), pairs
