"""Decode model scores using exclusively the raw document and predicted spans."""
import torch
from corpus_v4 import ATTR, TENDENCY, raw_prediction
from normalizer_v4 import TermNormalizer
from model import pack


def candidates(logits, threshold, limit):
    # Stable tie handling for deterministic CPU/GPU selection.
    hits = (logits > threshold).nonzero()
    if hits.shape[0]>limit:
        values = logits[tuple(hits.T)]
        hits = hits[torch.argsort(values,descending=True,stable=True)[:limit]]
    return sorted(map(tuple,hits.cpu().tolist()))


def nearest(cores, attrs):
    pairs = set()
    for j,(_,l,r) in enumerate(attrs):
        def distance(i):
            a,b = cores[i]
            return max(l-b,a-r,0), abs(l+r-a-b), a
        pairs.add((min(range(len(cores)), key=distance),j))
    return pairs


def threshold_pair(value):
    if isinstance(value, dict):
        return float(value['anatomy_list']), float(value['character'])
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError('分类型阈值须包含部位与描述两个值')
        return float(value[0]), float(value[1])
    return float(value), float(value)


def event_records(win, cores, attrs, states, pairs, aliases=None):
    aliases = aliases or TermNormalizer()
    values = []
    for i, core in enumerate(cores):
        l,r = win.raw(core)
        name = aliases.canonicalize(win.text[l:r].strip(), 'core_name')
        if not name:
            continue
        event = {'core_name':name,'tendency':TENDENCY[states[i]],'anatomy_list':[],'character':[]}
        for j,(role,a,b) in enumerate(attrs):
            if (i,j) in pairs:
                p,q = win.raw((a,b))
                term = aliases.canonicalize(win.text[p:q].strip(), ATTR[role])
                if term and term not in event[ATTR[role]]:
                    event[ATTR[role]].append(term)
        # Overlap: keep the view with the most surrounding context for this occurrence.
        margin = min(core[0]-1,len(win.ids)-2-core[1])
        values.append(((l,r),margin,event))
    return values


@torch.inference_mode()
def predict(model, windows, rows, config, device, aliases=None):
    model.eval()
    result = [{} for _ in rows]
    batch_size = config['batch_size']
    for start in range(0,len(windows),batch_size):
        batch = windows[start:start+batch_size]
        ids,mask,valid = pack(batch,device,model.bert.config.pad_token_id)
        features,subject,modifiers = model(ids,mask,valid)
        for k,win in enumerate(batch):
            cores = [hit[1:] for hit in candidates(subject[k],config['threshold'],config['max_cores'])]
            if not cores:
                continue
            attrs = candidates(modifiers[k],config['threshold'],config['max_attrs'])
            states, links = model.classify(features[k],valid[k],cores,attrs)
            if links is not None:
                cutoffs = threshold_pair(config['link_threshold'])
                pairs = {(i, j) for i in range(len(cores)) for j, attr in enumerate(attrs)
                         if links[i, j] > cutoffs[attr[0]]}
            else:
                pairs = nearest(cores,attrs)
            existing = result[win.doc]
            for key,margin,event in event_records(win,cores,attrs,states.argmax(-1).tolist(),pairs,aliases):
                if key not in existing or margin>existing[key][0]:
                    existing[key] = margin,event
    return [raw_prediction(row,[events[k][1] for k in sorted(events)]) for row,events in zip(rows,result)]

@torch.inference_mode()
def predict_link_sweep(model, windows, rows, config, device, thresholds, aliases=None):
    """Sweep two type-specific cutoffs on one model pass and fixed span candidates."""
    thresholds = tuple(sorted(set(threshold_pair(value) for value in thresholds)))
    if not thresholds:
        raise ValueError('至少需要一个关联阈值')
    learned={value:[{} for _ in rows] for value in thresholds}
    nearest_only=[{} for _ in rows]
    model.eval()
    batch_size=config['batch_size']
    for start in range(0,len(windows),batch_size):
        batch=windows[start:start+batch_size]
        ids,mask,valid=pack(batch,device,model.bert.config.pad_token_id)
        features,subject,modifiers=model(ids,mask,valid)
        for k,win in enumerate(batch):
            cores=[hit[1:] for hit in candidates(subject[k],config['threshold'],config['max_cores'])]
            if not cores:
                continue
            attrs=candidates(modifiers[k],config['threshold'],config['max_attrs'])
            states,links=model.classify(features[k],valid[k],cores,attrs)
            if links is None and attrs:
                raise ValueError('关联阈值扫描需要带关系解码头的模型')
            if links is None:
                links=features.new_empty((len(cores),0),dtype=torch.float32)
            state_ids=states.argmax(-1).tolist()
            predictions_by_decoder=[(nearest_only,nearest(cores,attrs))]
            for threshold in thresholds:
                pairs = {(i, j) for i in range(len(cores)) for j, attr in enumerate(attrs)
                         if links[i, j] > threshold[attr[0]]}
                predictions_by_decoder.append((learned[threshold],pairs))
            for destination,pairs in predictions_by_decoder:
                existing=destination[win.doc]
                for key,margin,event in event_records(win,cores,attrs,state_ids,pairs,aliases):
                    if key not in existing or margin>existing[key][0]:
                        existing[key]=margin,event
    nearest_predictions=[raw_prediction(row,[events[k][1] for k in sorted(events)])
                         for row,events in zip(rows,nearest_only)]
    learned_predictions={threshold:[raw_prediction(row,[events[k][1] for k in sorted(events)])
                                   for row,events in zip(rows,per_doc)]
                         for threshold,per_doc in learned.items()}
    return nearest_predictions,learned_predictions

