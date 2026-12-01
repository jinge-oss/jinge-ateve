"""Score archived query–chunk pairs locally with the pinned BGE reranker."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[2] / "releases/ranking104-oracle-20261111/training/data/records.jsonl"
REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
WEIGHTS_SHA256 = "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286"
MAX_LENGTH = 512


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read_pairs(path: Path):
    row_count = 0
    lookup = {}
    pairs = []
    row_to_pair = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            text = (row["query"], row["chunk"])
            if not all(isinstance(s, str) and s.strip() for s in text):
                raise ValueError(f"expected nonempty query and chunk at row {row_count}")
            pair = lookup.get(text)
            if pair is None:
                pair = len(pairs)
                lookup[text] = pair
                pairs.append(text)
            row_to_pair.append(pair)
            row_count += 1
    return pairs, np.asarray(row_to_pair, dtype=np.int32)


def tokenize_pairs(tokenizer, pairs):
    tokens = []
    for start in range(0, len(pairs), 512):
        q, p = zip(*pairs[start:start + 512], strict=True)
        tokens.extend(tokenizer(list(q), list(p), max_length=MAX_LENGTH, truncation=True,
                                return_attention_mask=False, return_token_type_ids=False)["input_ids"])
    return tokens


def buckets_by_length(tokens, indices):
    buckets = defaultdict(list)
    for i in indices:
        # Reuse sequence shapes while limiting padding to at most 15 tokens.
        padded = ((len(tokens[i]) + 15) // 16) * 16
        buckets[padded].append(i)
    return buckets


@torch.inference_mode()
def infer_batch(model, tokenizer, tokens, indices, width, device):
    ids = np.full((len(indices), width), tokenizer.pad_token_id, dtype=np.int32)
    mask = np.zeros_like(ids)
    for row, i in enumerate(indices):
        length = len(tokens[i])
        ids[row, :length] = tokens[i]
        mask[row, :length] = 1
    inputs = torch.from_numpy(ids).to(device)
    attention = torch.from_numpy(mask).to(device)
    scores = model(input_ids=inputs, attention_mask=attention).logits.float().cpu().numpy()
    if scores.shape != (len(indices), 1) or not np.isfinite(scores).all():
        raise ValueError("expected one finite logit per pair")
    return scores[:, 0]


def save_checkpoint(path, metadata, logits):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, metadata=json.dumps(metadata, sort_keys=True), logits=logits)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--records", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=HERE / "scores")
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--probe", type=int, default=0, help="Score a deterministic subsample to estimate speed")
    args = parser.parse_args()
    if args.batch_size < 1 or args.probe < 0:
        raise ValueError("batch size must be positive, probe size nonnegative")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Metal/MPS is unavailable")
    device = torch.device(args.device)
    if args.device == "cpu":
        torch.set_num_threads(6)

    names = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
    checkpoint_hashes = {name: sha(args.checkpoint / name) for name in names}
    if checkpoint_hashes["model.safetensors"] != WEIGHTS_SHA256:
        raise ValueError("checkpoint does not match the official pinned BGE weights")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True, trust_remote_code=False)
    precision = torch.float16 if args.device == "mps" else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(
        args.checkpoint, local_files_only=True, trust_remote_code=False,
        dtype=precision, attn_implementation="sdpa",
    ).eval().to(device)

    # Independent public smoke test from the model card.
    smoke = tokenize_pairs(tokenizer, [
        ("what is panda?", "hi"),
        ("what is panda?", "The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear or simply "
         "panda, is a bear species endemic to China."),
    ])
    smoke_logits = infer_batch(model, tokenizer, smoke, [0, 1], max(map(len, smoke)), device)
    if smoke_logits[1] <= smoke_logits[0]:
        raise ValueError("the matched public smoke example should score higher")
    print(f"Pinned model loaded on {device}; public smoke logits {smoke_logits.tolist()}.", flush=True)

    pairs, row_to_pair = read_pairs(args.records)
    records_sha = sha(args.records)
    started = time.perf_counter()
    tokens = tokenize_pairs(tokenizer, pairs)
    n = len(pairs)
    tokenization_seconds = time.perf_counter() - started
    run_metadata = {
        "model": "BAAI/bge-reranker-v2-m3", "revision": REVISION, "checkpoint_sha256": checkpoint_hashes,
        "records_sha256": records_sha, "score_script_sha256": sha(Path(__file__)),
        "rows": len(row_to_pair), "unique_pairs": n, "max_length": MAX_LENGTH,
        "max_length_hits": sum(len(ids) == MAX_LENGTH for ids in tokens),
        "device": args.device, "dtype": str(precision), "batch_size": args.batch_size,
        "torch_version": torch.__version__, "transformers_version": __import__("transformers").__version__,
        "scoring": "raw logit on (raw query, saved chunk), longest-first truncation, no labels",
    }
    print(f"Tokenized {n} unique pairs for {len(row_to_pair)} rows in {tokenization_seconds:.1f}s.", flush=True)

    indices = list(range(n))
    if args.probe:
        indices = sorted(np.random.default_rng(20261116).choice(n, min(args.probe, n), replace=False).tolist())
    logits = np.full(n, np.nan, dtype=np.float32)
    if not args.probe:
        args.output.mkdir(parents=True, exist_ok=True)
        state = args.output / "partial.npz"
        finished = args.output / "scores.npz"
        if finished.exists():
            raise FileExistsError(f"completed scores already exist: {finished}")
        if state.exists():
            with np.load(state, allow_pickle=False) as previous:
                if json.loads(str(previous["metadata"])) != run_metadata or previous["logits"].shape != (n,):
                    raise ValueError("cannot resume from a different scoring configuration or input")
                logits = previous["logits"].astype(np.float32, copy=True)

    todo = [i for i in indices if not np.isfinite(logits[i])]
    done_at_start = len(indices) - len(todo)
    buckets = buckets_by_length(tokens, todo)
    completed = done_at_start
    started = time.perf_counter()
    batch_count = 0
    for width, group in sorted(buckets.items()):
        batch_size = args.batch_size
        for start in range(0, len(group), batch_size):
            batch = group[start:start + batch_size]
            logits[batch] = infer_batch(model, tokenizer, tokens, batch, width, device)
            completed += len(batch)
            batch_count += 1
            if batch_count % 32 == 0:
                elapsed = time.perf_counter() - started
                print(f"Scored {completed}/{len(indices)} unique pairs in {elapsed:.1f}s this session.", flush=True)
                if not args.probe:
                    save_checkpoint(state, run_metadata, logits)
    elapsed = time.perf_counter() - started
    if not np.isfinite(logits[indices]).all():
        raise ValueError("incomplete score coverage")
    print(f"Completed {completed}/{len(indices)} unique pairs; {elapsed:.1f}s scoring this session.", flush=True)
    if not args.probe:
        meta = {**run_metadata, "scoring_seconds_this_session": elapsed, "warm_start_pairs": done_at_start,
                "tokenization_seconds": tokenization_seconds, "public_smoke_logits": smoke_logits.tolist()}
        save_checkpoint(finished, meta, logits[row_to_pair])
        if state.exists():
            state.unlink()


if __name__ == "__main__":
    main()
