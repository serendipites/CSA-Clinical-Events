"""Offline paired experiments for CHIP-CDEE. See phase5/README.md."""

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
import transformers
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_model, save_model

from association_metrics import scores, sufficient_counts
from corpus_v4 import build_windows, check_split, read_rows, stats_for_rows
from phase5 import weights
from phase5.inference import load_model as make_model
from phase5.inference import predict

from phase5.terms import Terms
from run import create_optimizer, device_for, digest, epoch_train

BASE = Path(__file__).resolve().parent
SPLIT = BASE / "experiment_splits/v1"
TERMS = BASE / "phase4/verified_terms.json"
ROOT = BASE / "runs-paper-v5"

DISK_RESERVE = 8 * 1024**3

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def require_space(folder, additional):
    free = shutil.disk_usage(folder).free
    if free < additional + DISK_RESERVE:
        raise OSError(
            f"Insufficient disk space at {folder}. Free {free / 1e9:.2f} GB, "
            f"need {(additional + DISK_RESERVE) / 1e9:.2f} GB including an 8 GiB reserve. "
            "Choose a larger volume with --out or free disk space."
        )
    return free


def save_best(model, saved, epoch):
    # Both paths live on the same volume. A failed write cannot replace the last good checkpoint.
    saved = Path(saved)
    size = sum(t.numel() * t.element_size() for t in (*model.parameters(), *model.buffers()))
    require_space(saved.parent, size + 2**20)
    with tempfile.NamedTemporaryFile(
        dir=saved.parent, prefix="candidate-", suffix=".safetensors", delete=False
    ) as f:
        tmp = Path(f.name)
    try:
        save_model(model, str(tmp), metadata={"epoch": str(epoch)})
        with safe_open(str(tmp), framework="pt", device="cpu") as header:
            if header.metadata().get("epoch") != str(epoch) or not header.keys():
                raise ValueError(f"Incomplete checkpoint at {tmp}")
        tmp.replace(saved)
    except (OSError, SafetensorError) as exc:
        free = shutil.disk_usage(saved.parent).free
        raise RuntimeError(
            f"Checkpoint write failed at {saved} (free {free / 1e9:.2f} GB, "
            f"epoch {epoch}). Existing best weights have been preserved. {exc}"
        ) from exc
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Saved best epoch {epoch}: {saved} ({saved.stat().st_size:,} bytes)", flush=True)


def checkpoint_size(cfg):
    return 1_010_000_000 if cfg["method"] == "mengzi" else 430_000_000
