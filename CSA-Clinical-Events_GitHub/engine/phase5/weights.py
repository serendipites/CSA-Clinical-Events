"""Fetch pinned public encoders. Verify Git blobs or LFS SHA-256 before use."""

import argparse
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parent
MODELS = {
    "mcbert": (
        "junnyu/bert_chinese_mc_base",
        "ef8daad8e9da8105c084f4e57b4f935b0504edd5",
        {
            "config.json": (755, "fb118bdd4c38963c273d6eac49407bed3728029e"),
            "vocab.txt": (109540, "ca4f9781030019ab9b253c6dcb8c7878b6dc87a5"),
            "pytorch_model.bin": (
                411618087,
                "c40a87cd1606a746591abecd8f8e4435701338d5eb94a5687af5bb467861333b",
            ),
        },
    ),
    "mengzi": (
        "Langboat/mengzi-t5-base",
        "6616a21ba6f42867e2c14ef4c84ef44e22af3248",
        {
            "config.json": (659, "b98ba22da7653a3133b8ef006c39ddc35c7d5431"),
            "spiece.model": (725135, "e0dc796e4a3d83ccbeb33b35ce905c5821b427f19343e1bdad7d0b47a3317cac"),
            "model.safetensors": (
                990345066,
                "009dccd3434f57793b1784296bf0d73c9d75d1ae118f44fc0ae3b2dd8736cb98",
            ),
        },
    ),
}


def verify(path, spec):
    size, checksum = spec
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"File missing or size mismatch: {path}")
    h = hashlib.sha256() if len(checksum) == 64 else hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    if h.hexdigest() != checksum:
        raise ValueError(f"Checksum mismatch: {path}")


def prepare(name, download=False):
    repo, rev, files = MODELS[name]
    root = BASE / "models" / name
    for filename, spec in files.items():
        path = root / filename
        if not path.exists() and download:
            root.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(filename + ".part")
            errors = []
            for host in ("hf-mirror.com", "huggingface.co"):
                try:
                    url = f"https://{host}/{repo}/resolve/{rev}/{filename}"
                    print("Downloading", url, flush=True)
                    with requests.get(url, stream=True, timeout=(12, 90)) as r:
                        r.raise_for_status()
                        with tmp.open("wb") as f:
                            for chunk in r.iter_content(2**20):
                                f.write(chunk)
                    verify(tmp, spec)
                    os.replace(tmp, path)
                    break
                except (requests.RequestException, ValueError) as e:
                    errors.append(f"{host}: {type(e).__name__}")
            else:
                raise RuntimeError(f"{filename} download failed: {errors}")
        verify(path, spec)
        print("Verified", path.name, name, flush=True)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda k: prepare(k, args.download), MODELS))
