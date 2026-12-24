"""Controlled comparison of GPLinker and HybridGP, keeping the V5 code immutable."""
import argparse
import gc
import json
import math
import os
import random
import tempfile
import time
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE / 'runs-paper-v6'
TEMP = BASE.parent / '.runtime' / 'tmp'
TEMP.mkdir(parents=True, exist_ok=True)
for key in ('TEMP', 'TMP', 'TMPDIR'):
    os.environ[key] = str(TEMP)
os.environ['MPLCONFIGDIR'] = str(BASE.parent / '.runtime' / 'matplotlib')
os.environ['CUDA_CACHE_PATH'] = str(BASE.parent / '.runtime' / 'cuda')
os.environ['HF_HUB_OFFLINE'] = '1'

import torch
from transformers import BertTokenizerFast
import run_v5 as v5
from run_v5 import read
from phase5 import recovery

from phase5.terms import inputs
from phase6 import terms as rules



def prepare(train, tokenizer):
    modes, review = rules.fit_modes(train, v5.TERMS)
    audits = {}
    for mode, terms in modes.items():
        aligned, changed = terms.align_rows(train)
        windows, audit = v5.build_windows(aligned, tokenizer, 384, 96, labeled=True, aliases=terms)
        audit['compositional_events'] = changed
        usable = sum(c not in w.uncertain_links for w in windows for c, _ in w.edges)
        audits[mode] = dict(counts=audit, usable_links=usable)
        if mode == 'expanded':
            edits = Counter(b['core_name'] for original, copy in zip(train, aligned)
                            for a,b in zip(original['event'], copy['event'])
                            if a['core_name'] != b['core_name'])
            for item in review:
                item['compound_rewrites'] = edits[item['surface']] if item['field'] else None
    return modes, review, audits


def audit_rows(audits):
    fields = sorted({field for a in audits.values() for field in a['counts']})
    return [dict(mode=k, **{f:a['counts'].get(f,0) for f in fields}, usable_links=a['usable_links'])
            for k,a in audits.items()]


def diagnostics(gold, raw, terms):
    names, restored, changes = rules.restore_predictions(raw, terms)
    def summarize(rows):
        pred = v5.stats_for_rows(rows)
        metrics = v5.scores(gold, pred)
        return {key: metrics[key] for key in ('strict_micro', 'association_edge_micro')}
    detail = dict(changes=changes, surface=summarize(raw), renamed=summarize(names),
                  final=summarize(restored))
    for key, field in [('TP', 'added_correct_edges'), ('FP', 'added_incorrect_edges')]:
        detail[field] = (detail['final']['association_edge_micro'][key]
                         - detail['renamed']['association_edge_micro'][key])
    for pain, label in [(True, 'pain'), (False, 'other')]:
        def subset(data):
            return {i: [e for e in events if (e[0] == '疼痛') == pain] for i, events in data.items()}
        metrics = v5.scores(subset(gold), subset(v5.stats_for_rows(restored)))
        detail[label] = {k: metrics[k] for k in ('strict_micro', 'association_edge_micro')}
    return restored, detail


def score(model, tok, rows, terms, cfg, device):
    pred, _ = v5.predict(model, tok, inputs(rows), terms, cfg, device)
    return v5.scores(v5.stats_for_rows(rows), v5.stats_for_rows(pred))


def train_one(folder, cfg, train, dev, terms, expected, pretrained, device, pause=False):
    seed = cfg['seed']
    torch.manual_seed(seed)
    random.seed(seed)
    model, tok = v5.make_model(cfg, pretrained)
    model.to(device)
    aligned, changed = terms.align_rows(train)
    windows, audit = v5.build_windows(aligned, tok, cfg['max_length'], cfg['stride'],
                                      labeled=True, aliases=terms)
    audit['compositional_events'] = changed
    if audit != expected['counts'] or terms.export() != cfg['protocol']['modes'][cfg['mode']]:
        raise ValueError('Training alignment or vocabulary differs from the shared protocol')
    opt = v5.create_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='max', factor=0.5, patience=cfg['lr_patience'], threshold=cfg['min_delta'],
        threshold_mode='abs', min_lr=[g['initial_lr'] * 0.01 for g in opt.param_groups])
    meta = {'config.json': cfg, 'terms.json': terms.export(), 'audit.json': audit}
    if (folder / 'resume.pt').exists():
        if any(v5.read(folder / k) != value for k, value in meta.items()):
            raise ValueError('Recovery settings differ, existing run retained')
        epoch, best, peak, ref, stale = recovery.restore_state(folder, cfg, model, opt, scheduler)
    else:
        folder.mkdir()
        for key, value in meta.items():
            v5.write(folder / key, value)
        epoch = peak = stale = 0
        best = ref = -math.inf
    saved = folder / 'best.safetensors'
    while epoch < cfg['epochs'] and stale < cfg['patience']:
        epoch += 1
        start = time.monotonic()
        losses = v5.epoch_train(model, windows, opt, cfg, None, device, epoch)
        dev_scores = score(model, tok, dev, terms, cfg, device)
        f1 = dev_scores['strict_micro']['F1']
        if not all(map(math.isfinite, [f1, *losses.values()])):
            raise ValueError('Invalid training loss or validation F1')
        scheduler.step(f1)
        record = dict(epoch=epoch, losses=losses, dev_F1=f1, lr=opt.param_groups[0]['lr'],
                      seconds=round(time.monotonic()-start, 2))
        with (folder / 'history.jsonl').open('a', encoding='utf8') as f:
            f.write(json.dumps(record, allow_nan=False) + '\n')
        if f1 > best:
            v5.save_best(model, saved, epoch)
            best, peak = f1, epoch
        if f1 > ref + cfg['min_delta']:
            ref, stale = f1, 0
        else:
            stale += 1
        print(f'{folder.name} epoch={epoch} loss={sum(losses.values()):.7g} dev={f1:.2%} '
              f'best={best:.2%}@{peak} stale={stale}', flush=True)
        if recovery.due(epoch, cfg['epochs'], stale >= cfg['patience']):
            v5.require_space(folder, 5*v5.checkpoint_size(cfg))
            recovery.save_state(folder, cfg, model, opt, scheduler, epoch, peak, ref, stale)
            if pause:
                return False
    del opt, scheduler
    v5.load_model(model, str(saved), device='cpu', strict=True)
    selected = dict(epoch=peak, criterion=cfg['selection'], value=best, epochs_completed=epoch,
                    weights_sha256=v5.digest(saved), terms_sha256=v5.digest(folder / 'terms.json'))
    v5.write(folder / 'selection_lock.json', selected)
    development = score(model, tok, dev, terms, cfg, device)
    if development['strict_micro']['F1'] != best:
        raise ValueError('Best checkpoint failed development replay')
    if cfg['smoke']:
        rows = dev
    else:
        path = v5.SPLIT / 'calibration.json'
        if v5.digest(path) != cfg['protocol']['reference']['protocol']['split']['calibration']:
            raise ValueError('Calibration data changed')
        rows = v5.read_rows(path)
        v5.check_split(train + dev, rows)
    # Decode twice at fixed weights to check post-processing with no gold input.
    plain = inputs(rows)
    raw, _ = v5.predict(model, tok, plain, v5.Terms(), cfg, device)
    pred, _ = v5.predict(model, tok, plain, terms, cfg, device)
    gold = v5.stats_for_rows(rows)
    restored, diag = diagnostics(gold, raw, terms)
    if restored != pred:
        raise ValueError('Unexplained difference between raw and restored predictions')
    guess = v5.stats_for_rows(pred)
    result = dict(model=cfg['method'], mode=cfg['mode'], seed=seed, smoke=cfg['smoke'],
                  selection=selected, dev=development, metrics=v5.scores(gold, guess),
                  counts=v5.sufficient_counts(gold, guess).astype(int).tolist(),
                  split=cfg['protocol']['evaluation'], diagnostics=diag)
    v5.write(folder / 'metrics.json', result)
    v5.write(folder / 'predictions.json', [dict(index=i, surface=a['event'], final=b['event'])
                                          for i, (a,b) in enumerate(zip(raw,pred))])
    files = [*meta, 'best.safetensors', 'history.jsonl', 'selection_lock.json', 'metrics.json',
             'predictions.json']
    v5.write(folder / 'complete.json', {'sha256': {k: v5.digest(folder / k) for k in files}})
    recovery.cleanup(folder)
    return True

def verify(folder, cfg, weights=False):
    if not (folder / 'complete.json').is_file():
        return False
    hashes = read(folder / 'complete.json')['sha256']
    if set(hashes) != {'config.json','terms.json','audit.json','metrics.json','history.jsonl',
                       'selection_lock.json','predictions.json','best.safetensors'}:
        raise ValueError('Unexpected completion record: ' + str(folder))
    if read(folder / 'config.json') != cfg or read(folder / 'terms.json') != cfg['protocol']['modes'][cfg['mode']]:
        raise ValueError('Configuration changed: ' + str(folder))
    for name, digest in hashes.items():
        if name == 'best.safetensors' and not weights:
            continue
        if v5.digest(folder / name) != digest:
            raise ValueError('Modified V6 output: ' + str(folder / name))
    return True
