"""MC-BERT + GlobalPointer, supervised attribute boundaries and gated type residuals."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from decode_v4 import candidates
from model import ClinicalGP, pack, span_loss


class HybridGP(ClinicalGP):
    def __init__(self, bert, *, enhance=True, residual=True):
        super().__init__(
            bert,
            dict(head_size=64, context=False, association="learned", links=True, rope=True, dropout=0.1),
        )
        self.enhance = enhance
        self.residual = residual
        if enhance:
            self.boundary = nn.Linear(bert.config.hidden_size, 4)
        if residual:
            self.left = nn.Linear(128, 2 * 32)
            self.right = nn.Linear(128, 2 * 32)
            self.gates = nn.Linear(128, 2)
            nn.init.zeros_(self.gates.weight)
            nn.init.constant_(self.gates.bias, -2.0)

    def features(self, ids, mask, valid):
        h, subjects, attrs = super().forward(ids, mask, valid)
        bounds = None
        if self.enhance:
            # B x role x start/end x token. Preserve the GP validity/triangular mask.
            bounds = self.boundary(h).float().transpose(1, 2).reshape(len(h), 2, 2, h.shape[1])
            attrs = attrs + 0.25 * (bounds[:, :, 0, :, None] + bounds[:, :, 1, None, :])
        return h, subjects, attrs, bounds

    def forward(self, ids, mask, valid):
        return self.features(ids, mask, valid)[:3]

    def classify(self, hidden, valid, cores, attrs, relation_logits=None):
        state, links = super().classify(hidden, valid, cores, attrs)
        if not self.residual or links is None:
            return state, links
        c, _ = self.span_vectors(hidden, cores)
        a, _ = self.span_vectors(hidden, [v[1:] for v in attrs])
        roles = torch.tensor([v[0] for v in attrs], device=hidden.device)
        idx = torch.arange(len(attrs), device=hidden.device)
        q = self.left(c).view(-1, 2, 32)[:, roles]
        k = self.right(a).view(-1, 2, 32)[idx, roles]
        typed = (q.float() * k.float().unsqueeze(0)).sum(-1) / math.sqrt(32)
        return state, links + self.gates(c).float().sigmoid()[:, roles] * typed

    def loss(self, windows, device, state_weights=None):
        ids, mask, valid = pack(windows, device, self.bert.config.pad_token_id)
        h, core, attr, bounds = self.features(ids, mask, valid)
        cg, ag, ignore = targets(windows, core.shape, attr.shape, device)
        loss = {"core": span_loss(core.masked_fill(ignore, -1e9), cg), "attr": span_loss(attr, ag)}
        if self.enhance:
            labels = torch.stack((ag.any(-1), ag.any(-2)), dim=2)
            logits = bounds.masked_fill(~valid[:, None, None, :], -1e9)
            # Multi-label CE per boundary channel, not BCE averaged over padded tokens.
            loss["boundary"] = 0.25 * span_loss(
                logits.flatten(1, 2).unsqueeze(-1), labels.flatten(1, 2).unsqueeze(-1)
            )
        states, labels, scores, edges = [], [], [], []
        for i, w in enumerate(windows):
            cores, attrs = sorted(w.cores), sorted(w.attrs)
            if not cores:
                continue
            st, link = self.classify(h[i], valid[i], cores, attrs)
            for j, c in enumerate(cores):
                if w.cores[c] >= 0:
                    states.append(st[j])
                    labels.append(w.cores[c])
                if link is not None and c not in w.uncertain_links:
                    scores.append(link[j])
                    edges.extend(float((c, a) in w.edges) for a in attrs)
        if states:
            loss["state"] = F.cross_entropy(torch.stack(states), torch.tensor(labels, device=device))
        if edges:
            y = torch.tensor(edges, device=device)
            weight = ((len(y) - y.sum()) / y.sum().clamp(min=1)).clamp(1, 8)
            loss["link"] = F.binary_cross_entropy_with_logits(torch.cat(scores), y, pos_weight=weight)
        return loss

    def decode(self, h, valid, tensors, i):
        core, attr = tensors
        cores = candidates(core[i, 0], 0, 64)
        if not cores:
            return [], [], [], set()
        attrs = candidates(attr[i], 0, 128)
        state, link = self.classify(h, valid, cores, attrs)
        pairs = set() if link is None else set(map(tuple, (link > 0).nonzero().tolist()))
        return cores, attrs, state.argmax(-1).tolist(), pairs


def targets(windows, core_shape, attr_shape, device):
    cg = torch.zeros(core_shape, dtype=torch.bool)
    ag = torch.zeros(attr_shape, dtype=torch.bool)
    ignore = torch.zeros_like(cg)
    for i, w in enumerate(windows):
        for left, r in w.cores:
            cg[i, 0, left, r] = True
        for left, r in w.ignored:
            ignore[i, 0, left, r] = True
        for t, left, r in w.attrs:
            ag[i, t, left, r] = True
    return cg.to(device), ag.to(device), ignore.to(device)
