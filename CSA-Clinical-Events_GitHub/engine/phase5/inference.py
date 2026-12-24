"""Raw-text prediction. No gold windows, event strings or labels enter the decoder."""

import torch
from transformers import BertModel, BertTokenizerFast

from corpus_v4 import ATTR, build_windows, raw_prediction
from decode_v4 import candidates
from model import pack
from phase5.baselines import GPLinker
from phase5.hybrid import HybridGP
from phase5.terms import inputs, records


def load_model(cfg, root):
    method = cfg["method"]
    if method not in ("gplinker", "v5"):
        raise ValueError(method)
    tok = BertTokenizerFast.from_pretrained(root, local_files_only=True)
    bert, info = BertModel.from_pretrained(
        root, add_pooling_layer=False, local_files_only=True, weights_only=True, output_loading_info=True
    )
    if info["missing_keys"] or info["mismatched_keys"] or len(tok) != bert.config.vocab_size:
        raise ValueError("Incomplete BERT checkpoint or vocabulary mismatch")
    if method == "gplinker":
        model = GPLinker(bert)
    else:
        model = HybridGP(bert, enhance=method != "no_span", residual=method != "no_residual")
    return model, tok


@torch.inference_mode()
def predict(model, tok, rows, terms, cfg, device):
    plain = inputs(rows)
    model.eval()
    windows, _ = build_windows(plain, tok, 384, 96, labeled=False)
    bs = cfg["batch_size"]
    merged = [{} for _ in plain]
    track = isinstance(model, HybridGP) and all("event" in r for r in rows)
    pool = [set() for _ in plain]
    for start in range(0, len(windows), bs):
        batch = windows[start : start + bs]
        ids, mask, valid = pack(batch, device, tok.pad_token_id)
        h, *values = model(ids, mask, valid)
        for i, w in enumerate(batch):
            cores, attrs, states, pairs = model.decode(h[i], valid[i], values, i)
            if track:
                for role, left, r in candidates(values[1][i], 0, 128):
                    a, b = w.raw((left, r))
                    field = ATTR[role]
                    pool[w.doc].add((field, terms.canonicalize(w.text[a:b].strip(), field)))
            doc = merged[w.doc]
            for key, margin, event in records(w, cores, attrs, states, pairs, terms):
                if key not in doc or margin > doc[key][0]:
                    doc[key] = margin, event
    predictions = [
        raw_prediction(row, [doc[k][1] for k in sorted(doc)]) for row, doc in zip(plain, merged)
    ]
    diag = {"windows": len(windows)}
    if track:
        # Diagnostic only. Repeated gold strings count by occurrence. No labels enter prediction.
        for field in ATTR:
            gold = [
                (i, v.strip()) for i, row in enumerate(rows) for e in row["event"] for v in e[field]
            ]
            hits = sum((field, value) in pool[i] for i, value in gold)
            diag[field] = {
                "gold": len(gold),
                "covered": hits,
                "text_coverage": hits / len(gold) if gold else None,
            }
    assert len(rows) == len(predictions)
    for row, pred in zip(rows, predictions):
        if "id" in row:
            pred["id"] = row["id"]
    return predictions, diag
