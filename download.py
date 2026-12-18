"""Fetch pinned public NQ data and checkpoints, verifying file hashes."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REPOS = {
    "ctx": ("facebook/dpr-ctx_encoder-single-nq-base", "5cc08ea4467ceb7e9b4f965fad9be840c9866b60"),
    "query": ("facebook/dpr-question_encoder-single-nq-base", "e3ac91b67a3e227718f9252380ce4a9c73b76edc"),
    "t5": ("google/flan-t5-small", "3f165fec11ea32927e99ed3cd31fda74647a4349"),
}


def fetch(url, dest, sha):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and hashlib.file_digest(dest.open("rb"), "sha256").hexdigest() == sha:
        return
    temp = dest.with_suffix(".part")
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=90) as response, temp.open("wb") as f:
        response.raise_for_status()
        for block in response.iter_content(1024 * 1024):
            digest.update(block)
            f.write(block)
    if digest.hexdigest() != sha:
        raise ValueError(f"SHA256 mismatch: {dest}")
    temp.replace(dest)
    print(dest.relative_to(ROOT), dest.stat().st_size, flush=True)


def model(key):
    repo, revision = REPOS[key]
    url = f"https://www.modelscope.cn/api/v1/models/{repo}/repo/files"
    response = requests.get(url, params={"Revision": revision, "Recursive": "true"}, timeout=30)
    response.raise_for_status()
    files = {x["Path"]: x["Sha256"] for x in response.json()["Data"]["Files"]}
    names = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    names += ["special_tokens_map.json", "model.safetensors"] if key == "t5" else ["vocab.txt", "pytorch_model.bin"]
    for name in names:
        fetch(f"https://www.modelscope.cn/models/{repo}/resolve/{revision}/{name}",
              DATA / key / name, files[name])


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(model, key) for key in REPOS]
        futures.append(pool.submit(
            fetch, "https://hf-mirror.com/datasets/xfact/nq-dpr/resolve/a93120d35a01e67b15bef4a0e3bb7963826f3015/dev.json",
            DATA / "dev.json", "eea6ae001461a4b4cfd800ff710e795e93741f9dc68e18bfed88fe3c82ee7c65"))
        for future in futures:
            future.result()
