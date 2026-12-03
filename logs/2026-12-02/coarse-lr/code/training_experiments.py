"""Refit five frozen LR arms on outer training folds and emit canonical judged-row scores."""

from __future__ import annotations

import argparse
import os
import csv
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
EXPERIMENTS = Path(os.environ.get("RERANK_ROOT", ".")).resolve() / "experiments"
ROOT = EXPERIMENTS.parent
TRAINING = EXPERIMENTS / "lr-fixed73-64-training-20261203"
DELIVERY = TRAINING / "delivery"
IMPORTANCE = EXPERIMENTS / "lr-91-boundary-pruning-20261202" / "importance" / "results"
ROLES = ("original73", "optimized73", "original64", "optimized64", "anchor88")
ANCHOR = "coef_abs_top88_c0p1"
NPZ_KEYS = ("row_indices", "fold_by_row", "label_to_pool", "dev_row_indices", "holdout_row_indices", *ROLES)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def history_reference(path, configs, n):
    scores = {name: {} for name in configs}
    proof = sha256()
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["split"] != "historical_test":
                raise ValueError("Historical reference prefix did not exhaust the requested configurations")
            config, query, score = row["configuration"], row["query_id"], row["ndcg_at_10"]
            if config not in scores:
                continue
            if query in scores[config]:
                raise ValueError(f"Repeated historical query for {config}")
            scores[config][query] = float(score)
            proof.update(f"{config}\t{query}\t{score}\n".encode())
            if all(len(values) == n for values in scores.values()):
                break
    if any(len(values) != n for values in scores.values()):
        raise ValueError("Historical reference prefix is incomplete")
    return scores, proof.hexdigest()


def anchor_oof_reference(path, count):
    values = {}
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["configuration"] == ANCHOR and row["split"] == "oof":
                query = row["query_id"]
                if query in values:
                    raise ValueError("Repeated X88 OOF query")
                values[query] = float(row["ndcg_at_10"])
                if len(values) == count:
                    return values
    raise ValueError("X88 archived OOF reference is incomplete")


def digest_lookup(benchmark):
    proof = sha256()
    for group in benchmark.groups:
        begin, end = group["start"], group["end"]
        for index, order in enumerate(group["source_order"], start=begin):
            proof.update(f"{index}\t{int(benchmark.mapping[index])}\t{group['query_id']}\t{order}\n".encode())
        if len(group["source_order"]) != end - begin:
            raise ValueError("The judged source order does not cover its query")
    return proof.hexdigest()


def digest_queries(benchmark, indices):
    return sha256("\n".join(benchmark.groups[index]["query_id"] for index in indices).encode()).hexdigest()


def compare_queries(benchmark, role, split, queries, scores, reference):
    row_scores = np.full(len(benchmark.pool104), np.nan)
    row_scores[benchmark.mapping] = scores
    records = benchmark.metrics(role, split, queries, row_scores)
    observed = {record["query_id"]: record["ndcg_at_10"] for record in records}
    if observed.keys() != reference.keys() or len(observed) != len(queries):
        raise ValueError(f"Archived query cohort differs for {role}/{split}")
    expected = np.asarray([reference[q] for q in observed])
    actual = np.asarray(list(observed.values()))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    return records, {"configuration": role, "split": split, "queries": len(queries),
                     "ndcg_at_10": float(actual.mean()), "max_query_absolute_error": float(np.max(np.abs(actual - expected)))}


def run(output):
    if output.exists():
        raise FileExistsError(output)
    stability = load("lr_outer_training", TRAINING / "stability/run.py")
    replay = stability.old
    lock_path = TRAINING / "selection/development-lock.json"
    manifest_path = DELIVERY / "manifest.json"
    protocol = stability.Protocol(lock_path)
    benchmark = protocol.b
    if len(benchmark.dev) != 2550 or len(benchmark.hist) != 638 or len(benchmark.folds) != 5 or len(benchmark.mapping) != 30705:
        raise ValueError("Unexpected frozen query, fold or judged-row counts")
    if np.intersect1d(benchmark.dev, benchmark.hist).size or len(np.unique(benchmark.mapping)) != len(benchmark.mapping):
        raise ValueError("Historical query overlap or non-bijective label mapping")
    manifest = replay.read(manifest_path)
    names = {role: manifest[role]["configuration"] for role in ROLES}
    expected_names = {"original73": "base73", "original64": "base64", "anchor88": "base88",
                      "optimized73": protocol.lock["winners"]["73"], "optimized64": protocol.lock["winners"]["64"]}
    if names != expected_names:
        raise ValueError("Delivered LR roles differ from the development-locked configurations")
    optimized_path = TRAINING / "selection/mix-fold-models.json"
    archived_mixes = replay.read(optimized_path)
    portable = load("lr_delivery_model", DELIVERY / "scorer.py")
    portable_models, artifact_audit = {}, {}
    for role, name in names.items():
        path = DELIVERY / manifest[role]["model"]
        expected_hash = protocol.anchors[name]["model_sha256"] if name in protocol.anchors else protocol.recipes[name]["sha256"]
        if replay.sha(path) != expected_hash or manifest[role]["sha256"] != expected_hash:
            raise ValueError(f"Delivered model hash differs for {role}")
        portable_models[role] = replay.read(path)
        artifact_audit[role] = {"configuration": name, "model": str(path.relative_to(ROOT)), "sha256": expected_hash,
                               "final_features": portable_models[role]["feature_names"], "fold_masks": manifest[role]["oof_masks"]}
    anchor_summary = replay.read(IMPORTANCE / "summary.json")
    for fold, mask in protocol.anchors["base88"]["fold_masks"].items():
        if anchor_summary["fold_feature_names"][fold][ANCHOR] != mask:
            raise ValueError(f"Archived X88 training-fold mask differs in fold {fold}")

    rows = np.arange(len(benchmark.mapping), dtype=np.int64)
    dev_rows = benchmark.helper.row_indices(benchmark.groups, benchmark.dev)
    hist_rows = benchmark.helper.row_indices(benchmark.groups, benchmark.hist)
    fold_by_row = np.full(len(rows), -2, dtype=np.int8)
    fold_by_row[hist_rows] = -1
    raw = {role: np.full(len(rows), np.nan) for role in ROLES}
    fold_audit = []
    for fold, (train_index, valid_index) in enumerate(benchmark.folds):
        train, valid = benchmark.dev[train_index], benchmark.dev[valid_index]
        valid_rows = benchmark.helper.row_indices(benchmark.groups, valid)
        if np.intersect1d(train, benchmark.hist).size or not np.all(fold_by_row[valid_rows] == -2):
            raise ValueError(f"Query or row leakage in fold {fold}")
        part = stability.Partition(protocol, train, valid, fold)
        lookup = np.full(len(benchmark.pool104), -1, dtype=np.int64)
        lookup[part.rows] = np.arange(len(part.rows))
        local = lookup[benchmark.mapping[valid_rows]]
        if (local < 0).any():
            raise ValueError(f"Judged validation rows escaped the complete validation pools in fold {fold}")
        normalized = {"fold": fold, "train_queries": len(train), "held_out_queries": len(valid),
                      "held_out_judged_rows": len(valid_rows), "train_query_ids_sha256": digest_queries(benchmark, train),
                      "held_out_query_ids_sha256": digest_queries(benchmark, valid), "role_max_saved_raw_score_error": {}}
        fold_by_row[valid_rows] = fold
        for role, name in names.items():
            fitted = part.fit(name)
            if fitted["feature_names"] != artifact_audit[role]["fold_masks"][str(fold)]:
                raise ValueError(f"Delivered fold mask differs for {role}/{fold}")
            scored = part.score(fitted)
            raw[role][valid_rows] = scored[local]
            saved = archived_mixes[name][str(fold)] if name in archived_mixes else part.saved_atomic(name, protocol.record(name))
            if saved is not None:
                if saved["feature_names"] != fitted["feature_names"]:
                    raise ValueError(f"Archived fold scorer mask changed for {role}/{fold}")
                expected = part.score(saved)
                np.testing.assert_allclose(scored, expected, rtol=1e-10, atol=1e-10)
                normalized["role_max_saved_raw_score_error"][role] = float(np.max(np.abs(scored - expected)))
        part.verify_replays()
        normalized["atomic_and_composition_max_score_errors"] = part.full_errors
        fold_audit.append(normalized)
        print(f"Refit {len(ROLES)} roles on outer fold {fold}, scored {len(valid_rows)} judged validation rows.", flush=True)
    if not np.array_equal(np.flatnonzero(fold_by_row >= 0), dev_rows) or not np.array_equal(np.flatnonzero(fold_by_row == -1), hist_rows):
        raise ValueError("Outer development-fold and historical row membership is incomplete")

    historical_path = TRAINING / "validation/per-query.csv"
    history, history_hash = history_reference(historical_path, names.values(), len(benchmark.hist))
    old_anchor = IMPORTANCE / "per-query.csv"
    archived_anchor_oof = anchor_oof_reference(old_anchor, len(benchmark.dev))
    hf = benchmark.pool104[benchmark.mapping[hist_rows]]
    aggregates, per_query = [], []
    for role, name in names.items():
        model = portable_models[role]
        scored = portable.LinearRanker(model).score(hf, benchmark.names104)
        native = benchmark.pair.make_predictor(model)(benchmark.values(model["feature_names"])[benchmark.mapping[hist_rows]])
        np.testing.assert_allclose(scored, native, rtol=1e-11, atol=1e-11)
        artifact_audit[role]["historical_raw_score_max_error_vs_native"] = float(np.max(np.abs(scored - native)))
        raw[role][hist_rows] = scored
        if not np.isfinite(raw[role]).all():
            raise ValueError(f"Incomplete or invalid judged scores for {role}")
        target = archived_anchor_oof if role == "anchor88" else protocol.expected_oof[name, "oof"]
        for split, queries, expected in (("oof", benchmark.dev, target), ("historical_test", benchmark.hist, history[name])):
            details, metric = compare_queries(benchmark, role, split, queries, raw[role], expected)
            per_query.extend(details)
            aggregates.append(metric)

    output.mkdir(parents=True)
    files = dict(row_indices=rows, fold_by_row=fold_by_row, label_to_pool=benchmark.mapping,
                 dev_row_indices=dev_rows, holdout_row_indices=hist_rows, **raw)
    np.savez_compressed(output / "scores.npz", **files)
    with np.load(output / "scores.npz", allow_pickle=False) as saved:
        if tuple(saved.files) != NPZ_KEYS:
            raise ValueError("Unexpected NPZ keys")
        for key, expected in files.items():
            np.testing.assert_array_equal(saved[key], expected)
    replay.write_csv(output / "metrics.csv", aggregates)
    replay.write_csv(output / "per-query.csv", per_query)
    replay.save(output / "audit.json", {"row_order": "Canonical judged global row 0 through 30704; label_to_pool is b.mapping.",
                "row_identity_sha256": digest_lookup(benchmark), "label_to_pool_sha256_int64_le": sha256(np.asarray(benchmark.mapping, dtype="<i8").tobytes()).hexdigest(),
                "fold_by_row_sha256_int8": sha256(fold_by_row.tobytes()).hexdigest(),
                "inputs_sha256": benchmark.fingerprints, "development_lock_sha256": replay.sha(lock_path),
                "development_oof_query_reference_sha256": replay.sha(TRAINING / "selection/oof-per-query.csv"),
                "archived_x88_query_reference_sha256": replay.sha(old_anchor),
                "archived_historical_reference": {"path": str(historical_path.relative_to(ROOT)),
                    "selected_historical_query_scores_sha256": history_hash, "queries_per_role": len(benchmark.hist)},
                "delivery_manifest_sha256": replay.sha(manifest_path), "optimized_fold_models_sha256": replay.sha(optimized_path),
                "roles": artifact_audit, "folds": fold_audit, "scores_sha256": replay.sha(output / "scores.npz"),
                "scope": "Fit preprocessing and coefficients within the original outer training queries only. The five model roles and training recipes were previously selected after repeated development evaluation, so OOF scoring does not eliminate model-selection bias. Historical predictions use the byte-verified released full-development models. Query score evaluation and reference reading are limited to the development and fixed historical cohorts."})
    print(f"Verified {len(per_query)} archived NDCG@10 scores and wrote {len(files)} arrays for {len(rows)} judged rows.", flush=True)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args().output.resolve())
