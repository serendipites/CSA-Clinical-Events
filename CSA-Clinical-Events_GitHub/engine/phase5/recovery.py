"""Atomic training checkpoints and process-scoped locking for the V5 experiment driver."""

import json
import math
import os
import random
import shutil
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import safe_open

from run import digest

INTERVAL = 5


@contextmanager
def training_lock(root):
    """Lock a byte for the life of the writer. The OS releases it even on a crash."""
    root = Path(root).resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    lock = root.with_name("." + root.name + ".training.lock")
    with lock.open("a+b") as handle:
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"1")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit(f"该实验目录已有训练进程或无法加锁，请勿重复启动。{root}") from exc
        yield


def due(epoch, last, stopped):
    return epoch == 1 or epoch % INTERVAL == 0 or epoch == last or stopped


def archive_unstarted(folder):
    """Called under the writer lock, only for incomplete folders with no recovery state."""
    folder = Path(folder)
    if folder.is_symlink() or folder.is_junction() or not folder.is_dir():
        raise ValueError(f"Unexpected training folder {folder}")
    if any((folder / name).exists() for name in ("complete.json", "resume.pt")):
        raise ValueError("Refusing to archive a complete or resumable run")
    archive = folder.parent / "interrupted"
    archive.mkdir(exist_ok=True)
    if (
        archive.resolve().parent != folder.parent.resolve()
        or archive.is_symlink()
        or archive.is_junction()
    ):
        raise ValueError("Unexpected archive directory")
    target = archive / f"{folder.name}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    folder.rename(target)
    print(f"无可续训断点，旧记录已保留于 {target}。当前种子将从第 1 轮开始。", flush=True)


def _atomic_copy(src, dst):
    # Keep the best at the last commit independent from subsequent best updates.
    tmp = dst.with_suffix(".copying")
    try:
        with src.open("rb") as f, tmp.open("wb") as g:
            shutil.copyfileobj(f, g, 2**20)
            g.flush()
            os.fsync(g.fileno())
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)


def _history(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def _best_path(folder, epoch):
    return folder / f"resume-best-{epoch}.safetensors"


def _validate_best(path, epoch):
    with safe_open(str(path), framework="pt", device="cpu") as header:
        if not header.keys() or (header.metadata() or {}).get("epoch") != str(epoch):
            raise ValueError(f"Checkpoint epoch does not match training state: {path}")


def save_state(folder, cfg, model, optimizer, scheduler, epoch, best_epoch, ref, stale):
    history = _history(folder / "history.jsonl")
    if [x["epoch"] for x in history] != list(range(1, epoch + 1)):
        raise ValueError("Discontinuous history. Last recovery file retained.")
    saved = folder / "best.safetensors"
    backup = _best_path(folder, best_epoch)
    _validate_best(saved, best_epoch)
    sha = digest(saved)
    if not backup.exists() or digest(backup) != sha:
        _atomic_copy(saved, backup)
    if digest(backup) != sha:
        raise OSError("Recovery best copy failed verification")
    state = dict(
        version=1,
        config=cfg,
        epoch=epoch,
        history=history,
        best_epoch=best_epoch,
        best_sha256=sha,
        ref=ref,
        stale=stale,
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict() if scheduler is not None else None,
        cpu_rng=torch.get_rng_state(),
        python_rng=random.getstate(),
        cuda_rng=torch.cuda.get_rng_state() if cfg["device"] == "cuda" else None,
    )
    tmp = folder / "resume.pt.partial"
    try:
        with tmp.open("wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(folder / "resume.pt")
    finally:
        tmp.unlink(missing_ok=True)
    for prev in folder.glob("resume-best-*.safetensors"):
        if prev != backup and prev.stem.removeprefix("resume-best-").isdigit():
            prev.unlink()
    print(f"断点已保存 {folder.name}，第 {epoch} 轮，最佳第 {best_epoch} 轮。", flush=True)


def restore_state(folder, cfg, model, optimizer, scheduler):
    state = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)
    if state.get("version") != 1 or state["config"] != cfg:
        raise ValueError(f"Checkpoint settings do not match: {folder}")
    history = state["history"]
    epoch = state["epoch"]
    best_epoch = state["best_epoch"]
    if not (1 <= best_epoch <= epoch <= cfg["epochs"]) or [x["epoch"] for x in history] != list(
        range(1, epoch + 1)
    ):
        raise ValueError("Invalid epoch sequence in recovery state")
    seq = cfg["method"] == "mengzi"
    if (state["scheduler"] is None) != (scheduler is None):
        raise ValueError("Scheduler mismatch in recovery state")
    values = [-x["dev_token_loss"] if seq else x["dev_F1"] for x in history]
    if not all(map(math.isfinite, values)) or values.index(max(values)) + 1 != best_epoch:
        raise ValueError("Best epoch does not match recovery history")
    source = _best_path(folder, best_epoch)
    if digest(source) != state["best_sha256"]:
        raise ValueError(f"Recovery weights changed: {source}")
    _validate_best(source, best_epoch)
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])
    # A crash after a newer best was written but before the next commit must not leak future results.
    saved = folder / "best.safetensors"
    path = folder / "history.jsonl"
    data = "".join(json.dumps(line, allow_nan=False) + "\n" for line in history)
    best_changed = saved.is_file() and digest(saved) != state["best_sha256"]
    history_changed = path.is_file() and path.read_bytes().replace(b"\r\n", b"\n") != data.encode("utf8")
    if history_changed or best_changed:
        rolled = folder / "rollback" / uuid.uuid4().hex[:12]
        rolled.mkdir(parents=True)
        if history_changed:
            shutil.copyfile(path, rolled / path.name)
        if best_changed:
            shutil.copyfile(saved, rolled / saved.name)
    if best_changed or not saved.exists():
        _atomic_copy(source, saved)
    if history_changed or not path.exists():
        tmp = folder / "history.recovering"
        tmp.write_text(data, encoding="utf8")
        tmp.replace(path)
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["cpu_rng"])
    if cfg["device"] == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"])
    print(f"恢复成功 {folder.name}，已完成第 {epoch} 轮，最佳第 {best_epoch} 轮。", flush=True)
    return epoch, max(values), best_epoch, state["ref"], state["stale"]


def cleanup(folder):
    if not (folder / "complete.json").is_file():
        raise ValueError("Recovery data must remain until final metrics are committed")
    (folder / "resume.pt").unlink(missing_ok=True)
    for prev in folder.glob("resume-best-*.safetensors"):
        if prev.stem.removeprefix("resume-best-").isdigit():
            prev.unlink()
