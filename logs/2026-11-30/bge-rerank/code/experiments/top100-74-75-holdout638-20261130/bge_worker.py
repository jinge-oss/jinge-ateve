"""Serve one request's fresh BGE logits over local JSON lines."""

import argparse
import json
from pathlib import Path
import sys
import time

BASELINE = Path(__file__).resolve().parents[1] / "x74-ranking-diagnosis-20261130/cross-encoder"
sys.path.insert(0, str(BASELINE))
from score_encoder import (MAX_LENGTH, REVISION, WEIGHTS_SHA256, infer_batch, sha, tokenize_pairs)

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def send(payload):
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--batch-size", type=int, default=48)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    if sha(args.checkpoint / "model.safetensors") != WEIGHTS_SHA256:
        raise ValueError("BGE weight hash mismatch")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    if args.device == "cpu":
        torch.set_num_threads(6)
    device = torch.device(args.device)
    dtype = torch.float16 if args.device == "mps" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.checkpoint, local_files_only=True, trust_remote_code=False,
        dtype=dtype, attn_implementation="sdpa",
    ).eval().to(device)
    sample = tokenize_pairs(tok, [("what is panda?", "hi"), ("what is panda?", "A panda is a bear.")])
    scores = infer_batch(model, tok, sample, [0, 1], max(map(len, sample)), device)
    if scores[0] >= scores[1]:
        raise ValueError("BGE public warmup failed")
    send({"status": "ready", "revision": REVISION, "device": args.device, "dtype": str(dtype),
          "batch_size": args.batch_size, "warmup_pairs": 2,
          "weight_sha256": WEIGHTS_SHA256,
          "tokenizer_hashes": {name: sha(args.checkpoint / name) for name in (
              "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")}})
    for line in sys.stdin:
        row = json.loads(line)
        pairs = [(row["query"], chunk) for chunk in row["chunks"]]
        started = time.perf_counter()
        tokens = tokenize_pairs(tok, pairs)
        tokenize_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        scores = np.empty(len(tokens), dtype=np.float32)
        ordered = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
        for i in range(0, len(ordered), args.batch_size):
            batch = ordered[i:i + args.batch_size]
            width = ((len(tokens[batch[-1]]) + 15) // 16) * 16
            scores[batch] = infer_batch(model, tok, tokens, batch, width, device)
        send({"logits": scores.tolist(), "tokenize_ms": tokenize_ms,
              "inference_ms": (time.perf_counter() - started) * 1000,
              "pairs": len(tokens), "max_length_hits": sum(len(t) == MAX_LENGTH for t in tokens)})


if __name__ == "__main__":
    main()
