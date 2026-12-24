"""Clinical event extractor. Adapted from the user's BERT + dual GlobalPointer."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from transformers import BertModel


class GlobalPointer(nn.Module):
    def __init__(self, hidden_size, num_types, head_size=64, use_rope=True, triangular=True):
        super().__init__()
        if head_size < 2 or head_size % 2:
            raise ValueError('head_size 需要为正偶数')
        self.num_types = num_types
        self.head_size = head_size
        self.use_rope = use_rope
        self.triangular = triangular
        self.dense = nn.Linear(hidden_size, num_types * head_size * 2)
        self.register_buffer('freq', 10000.0 ** (-torch.arange(0, head_size, 2).float()/head_size), persistent=False)

    def rotate(self, value, phase):
        a, b = value[..., ::2], value[..., 1::2]
        sin, cos = phase.sin().to(value.dtype), phase.cos().to(value.dtype)
        return torch.stack((a*cos - b*sin, a*sin + b*cos), -1).flatten(-2)

    def forward(self, inputs, valid):
        batch, length, _ = inputs.shape
        q, k = self.dense(inputs).view(batch,length,self.num_types,2,self.head_size).unbind(-2)
        if self.use_rope:
            phase = torch.arange(length, device=inputs.device)[:,None,None] * self.freq
            q, k = self.rotate(q,phase), self.rotate(k,phase)
        logits = torch.einsum('bmhd,bnhd->bhmn',q,k).float() / math.sqrt(self.head_size)
        allowed = valid[:,:,None] & valid[:,None,:]
        if self.triangular:
            allowed = allowed.triu()
        return logits.masked_fill(~allowed[:,None], -1e9)


def span_loss(logits, target):
    """Multi-label categorical cross entropy for each sample and GP channel."""
    zero = logits.new_zeros((*logits.shape[:2],1))
    pos = (-logits).masked_fill(~target, -1e9).flatten(2)
    neg = logits.masked_fill(target, -1e9).flatten(2)
    return (torch.logsumexp(torch.cat((pos,zero),-1),-1) +
            torch.logsumexp(torch.cat((neg,zero),-1),-1)).mean()


def pack(windows, device, pad_id):
    size = max(len(w.ids) for w in windows)
    ids = torch.full((len(windows),size),pad_id,dtype=torch.long)
    mask = torch.zeros_like(ids)
    valid = torch.zeros_like(ids,dtype=torch.bool)
    for i,window in enumerate(windows):
        end = len(window.ids)
        ids[i,:end] = torch.tensor(window.ids)
        mask[i,:end] = 1
        valid[i,:end] = torch.tensor([l<r for l,r in window.offsets])
    return ids.to(device),mask.to(device),valid.to(device)


class RelationPointer(nn.Module):
    """GPLinker-style token-pair pointer for relation heads or tails."""
    def __init__(self, hidden_size, num_relations=2, head_size=64, use_rope=True):
        super().__init__()
        self.pointer = GlobalPointer(hidden_size, num_relations, head_size, use_rope, triangular=False)

    def forward(self, inputs, valid):
        # Relation endpoints can occur in either textual order.
        logits = self.pointer(inputs, valid)
        return logits.masked_fill(~(valid[:, None, :, None] & valid[:, None, None, :]), -1e9)


class ClinicalGP(nn.Module):
    def __init__(self, bert: BertModel, config):
        super().__init__()
        self.bert = bert
        h = bert.config.hidden_size
        size = config['head_size']
        self.use_context = config['context']
        self.association = config.get('association', 'learned' if config['links'] else 'nearest')
        self.learn_links = self.association == 'learned'
        self.use_gplinker = self.association == 'gplinker'
        self.dropout = nn.Dropout(config['dropout'])
        self.event_pointer = GlobalPointer(h,1,size,config['rope'])
        self.argument_pointer = GlobalPointer(h,2,size,config['rope'])
        # Keep common parameters first for paired initialisation with the same seed.
        self.project = nn.Sequential(nn.Linear(2*h,128), nn.GELU(), nn.LayerNorm(128))
        self.state = nn.Linear(128,3)
        if self.learn_links:
            self.subject = nn.Linear(128,64)
            self.modifier = nn.Linear(128,64)
            self.role = nn.Embedding(2,128)
            self.relative = nn.Embedding(33,2)
            nn.init.zeros_(self.relative.weight)
        if self.use_gplinker:
            self.relation_head = RelationPointer(h, 2, size, config['rope'])
            self.relation_tail = RelationPointer(h, 2, size, config['rope'])
        if self.use_context:
            self.radius = config['radius']
            self.key = nn.Linear(h,128)
            self.value = nn.Linear(h,128)
            self.bias = nn.Embedding(2*self.radius+1,1)
            self.gate = nn.Linear(256,128)
            nn.init.zeros_(self.bias.weight)

    def forward(self, ids, mask, valid):
        features = self.dropout(self.bert(input_ids=ids,attention_mask=mask).last_hidden_state)
        return features, self.event_pointer(features,valid), self.argument_pointer(features,valid)

    def span_vectors(self, hidden, spans):
        idx = torch.tensor(spans,device=hidden.device,dtype=torch.long)
        return self.project(torch.cat((hidden[idx[:,0]],hidden[idx[:,1]]),dim=-1)), idx

    def classify(self, hidden, valid, cores, attrs, relation_logits=None):
        # Each state is conditional on one specific finding, even in a multi-event sentence.
        core, positions = self.span_vectors(hidden, cores)
        state_input = core
        if self.use_context:
            tokens = torch.arange(len(hidden), device=hidden.device)[None,:]
            delta = (tokens-positions[:,0:1]).clamp(max=0)+(tokens-positions[:,1:2]).clamp(min=0)
            local = (delta.abs()<=self.radius) & valid[None,:]
            logits = (core @ self.key(hidden).T).float() / math.sqrt(core.shape[-1])
            logits = logits + self.bias(delta.clamp(-self.radius,self.radius)+self.radius).squeeze(-1)
            weights = logits.masked_fill(~local,-1e9).softmax(-1)
            context = weights.to(hidden.dtype) @ self.value(hidden)
            gate = self.gate(torch.cat((core,context),-1)).sigmoid()
            state_input = core + gate * context
        state = self.state(state_input).float()
        if not attrs or self.association == 'nearest':
            return state, None
        if self.use_gplinker:
            if relation_logits is None:
                relation_head = self.relation_head(hidden.unsqueeze(0), valid.unsqueeze(0))[0]
                relation_tail = self.relation_tail(hidden.unsqueeze(0), valid.unsqueeze(0))[0]
            else:
                relation_head, relation_tail = relation_logits
            rows = []
            for core_span in cores:
                row = []
                for role, left, right in attrs:
                    row.append(torch.minimum(relation_head[role, core_span[0], left],
                                             relation_tail[role, core_span[1], right]))
                rows.append(torch.stack(row))
            return state, torch.stack(rows).float()
        attr, attr_pos = self.span_vectors(hidden, [a[1:] for a in attrs])
        kinds = torch.tensor([a[0] for a in attrs],device=hidden.device)
        # Independent edges allow two findings to share an anatomical site.
        links = (self.subject(core) @ self.modifier(attr+self.role(kinds)).T).float() / 8.0
        delta = attr_pos[None,:,0] - positions[:,0:1]
        links = links + self.relative.weight[delta.clamp(-16,16)+16,kinds[None,:]]
        return state, links

    def loss(self, windows, device, state_weights):
        ids,mask,valid = pack(windows,device,self.bert.config.pad_token_id)
        hidden, core_logit, attr_logit = self(ids,mask,valid)
        relation_head = relation_tail = None
        if self.use_gplinker:
            relation_head = self.relation_head(hidden, valid)
            relation_tail = self.relation_tail(hidden, valid)
            target_head = torch.zeros_like(relation_head, dtype=torch.bool)
            target_tail = torch.zeros_like(relation_tail, dtype=torch.bool)
            ignore_head = torch.zeros_like(target_head)
            ignore_tail = torch.zeros_like(target_tail)
        gold_core = torch.zeros(core_logit.shape,dtype=torch.bool)
        gold_attr = torch.zeros(attr_logit.shape,dtype=torch.bool)
        ignore = torch.zeros_like(gold_core)
        states, targets, pair_logits, edges = [], [], [], []
        for i,win in enumerate(windows):
            cores, attrs = sorted(win.cores), sorted(win.attrs)
            for left,right in cores:
                gold_core[i,0,left,right] = True
            for l,r in win.ignored:
                ignore[i,0,l,r] = True
            for role,l,r in attrs:
                gold_attr[i,role,l,r] = True
            if not cores:
                continue
            local_relations = (relation_head[i], relation_tail[i]) if self.use_gplinker else None
            state, link = self.classify(hidden[i],valid[i],cores,attrs,local_relations)
            for j,core in enumerate(cores):
                if win.cores[core]>=0:
                    states.append(state[j])
                    targets.append(win.cores[core])
                if link is not None and self.learn_links and core not in win.uncertain_links:
                    pair_logits.append(link[j])
                    edges.extend(float((core,a) in win.edges) for a in attrs)
            if self.use_gplinker:
                for core, attribute in win.edges:
                    if core in win.uncertain_links:
                        continue
                    role, left, right = attribute
                    target_head[i,role,core[0],left] = True
                    target_tail[i,role,core[1],right] = True
                for core in win.uncertain_links:
                    for role, left, right in win.attrs:
                        ignore_head[i,role,core[0],left] = True
                        ignore_tail[i,role,core[1],right] = True
        if self.use_gplinker:
            # A known positive pointer pair can share coordinates with an uncertain edge.
            ignore_head &= ~target_head
            ignore_tail &= ~target_tail
        losses = {'core':span_loss(core_logit.masked_fill(ignore.to(device),-1e9),gold_core.to(device)),
                  'attr':span_loss(attr_logit,gold_attr.to(device))}
        if targets:
            labels = torch.tensor(targets,device=device)
            losses['state'] = F.cross_entropy(torch.stack(states),labels,weight=state_weights)
        if self.use_gplinker:
            head_loss = span_loss(relation_head.masked_fill(ignore_head.to(device), -1e9), target_head.to(device))
            tail_loss = span_loss(relation_tail.masked_fill(ignore_tail.to(device), -1e9), target_tail.to(device))
            losses['link'] = (head_loss + tail_loss) / 2
        elif edges:
            target = torch.tensor(edges, device=device)
            # Batch imbalance correction is capped to limit outlying gradients.
            balance = ((len(edges)-target.sum()) / target.sum().clamp(min=1)).clamp(1,8)
            losses['link'] = F.binary_cross_entropy_with_logits(torch.cat(pair_logits),target,pos_weight=balance)
        return losses

