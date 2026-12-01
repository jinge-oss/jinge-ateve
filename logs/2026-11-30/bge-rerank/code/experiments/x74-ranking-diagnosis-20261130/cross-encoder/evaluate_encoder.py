"""Compare the X74 model, frozen Cross-Encoder and X74 plus its logit."""

from __future__ import annotations

import argparse
import csv
from hashlib import file_digest
import importlib.util
import json
import math
from pathlib import Path
from statistics import median
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
REF = HERE.parents[1] / "feature-selection74-text-signals-20261130"
FEATURE = "q_chunk_bge_reranker_v2_m3_logit"


def load_reference():
    spec = importlib.util.spec_from_file_location("x74_text_benchmark", REF / "run_experiment.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REF))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def evaluate_logits(helper, groups, query_indices, logits):
    flat = logits[helper.row_indices(groups, query_indices)]
    predictions = helper.split_flat_predictions(groups, query_indices, flat)
    return helper.evaluate_predictions(groups, query_indices, predictions)


def fit_augmented(ref, x, labels, groups, dev, splits, params, out):
    helper = ref.helper
    leaves, child = params["num_leaves"], params["min_child_samples"]
    folds = []
    oof_predictions = {}
    for fold, (train_pos, valid_pos) in enumerate(splits):
        train, valid = dev[train_pos], dev[valid_pos]
        predictions, _, detail = helper.fit_lgbm_cv_fold(
            x, labels, groups, train, valid, leaves, child, out / "x75_cross_encoder-training.jsonl", fold)
        oof_predictions.update(helper.split_flat_predictions(groups, valid, predictions))
        folds.append(detail)
    if set(oof_predictions) != set(dev):
        raise ValueError("OOF predictions do not cover the development queries")
    iterations = [row["best_iteration"] for row in folds]
    rounds = int(median(iterations))
    model = helper.fit_lgbm(x, labels, groups, dev, leaves, child, rounds)
    if model.num_feature() != x.shape[1] or model.current_iteration() != rounds:
        raise ValueError("unexpected augmented model shape")
    model.save_model(str(out / "x75_cross_encoder-development.txt"))

    oof, oof_rows = helper.evaluate_predictions(groups, dev, oof_predictions)
    train, train_rows = ref.evaluate(model, x, groups, dev, params)
    gains = model.feature_importance("gain")
    total_gain = gains.sum()
    return model, {
        "feature_count": x.shape[1], "refit_rounds": rounds, "fold_best_iterations": iterations, "folds": folds,
        "train_in_sample": train, "oof": oof,
        "new_feature": {"name": FEATURE, "splits": int(model.feature_importance("split")[-1]),
                        "gain": float(gains[-1]), "gain_fraction": float(gains[-1] / total_gain) if total_gain else 0.0},
    }, {"train": train_rows, "oof": oof_rows}


def summarize(ref, details, out):
    per_query, rows = [], []
    paired = {}
    for name, splits in details.items():
        paired[name] = {}
        for split, actual in splits.items():
            base = details["x74"]["oof" if split == "dev_frozen" else split]
            values, base_values = [], []
            for row, anchor in zip(actual, base, strict=True):
                if row["query_id"] != anchor["query_id"] or row["query_index"] != anchor["query_index"]:
                    raise ValueError("comparison query identity differs")
                value, previous = row["ndcg_at_10"], anchor["ndcg_at_10"]
                if (value is None) != (previous is None):
                    raise ValueError("comparison query eligibility differs")
                difference = None
                if value is not None:
                    values.append(value)
                    base_values.append(previous)
                    difference = value - previous
                per_query.append({"configuration": name, "split": split, "query_id": row["query_id"],
                                  "query_index": row["query_index"], "ndcg_at_10": value,
                                  "x74_ndcg_at_10": previous, "delta_vs_x74": difference})
            comparison = ref.replay.paired(values, base_values)
            paired[name][split] = comparison
            low, high = comparison["ci95"]
            rows.append({"configuration": name, "split": split, "queries": len(values),
                         "ndcg_at_10": comparison["variant_ndcg"], "x74_ndcg_at_10": comparison["baseline_ndcg"],
                         "delta_vs_x74": comparison["difference"], "ci95_low": low, "ci95_high": high,
                         "improved": comparison["improved"], "worsened": comparison["worsened"],
                         "unchanged": comparison["unchanged"]})
    for filename, table in (("metrics.csv", rows), ("per-query.csv", per_query)):
        with (out / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    return paired


def score_slices(ref, details, groups, audit_path):
    held = {name: {row["query_index"]: row for row in splits["holdout"]} for name, splits in details.items()}
    baseline = held["x74"]
    slices = {
        "best_grade_ge3": [i for i in baseline if max(groups[i]["labels"]) >= 3],
        "best_grade_lt3": [i for i in baseline if max(groups[i]["labels"]) < 3],
    }
    if audit_path is not None:
        audited = set()
        with audit_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                i = int(row["query_index"])
                if (i in audited or i not in baseline or row["query_id"] != baseline[i]["query_id"]
                        or not math.isclose(float(row["ndcg_at_10"]), baseline[i]["ndcg_at_10"], abs_tol=1e-12)):
                    raise ValueError("audited query does not match the frozen X74 holdout")
                audited.add(i)
                slices.setdefault(row["group"], []).append(i)
    return {
        name: {
            comparison: ref.replay.paired(
                [rows[i]["ndcg_at_10"] for i in indices], [baseline[i]["ndcg_at_10"] for i in indices])
            for comparison, rows in held.items()
        }
        for name, indices in slices.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=HERE / "scores/scores.npz")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--audit-sample", type=Path, default=HERE.parent / "error-audit/sample.csv")
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(HERE):
        raise ValueError("output must stay in the Cross-Encoder experiment directory")
    ref = load_reference()
    paths, groups, pools, labels, mapping, source_order, x74, names, dev, holdout, splits, split_manifest, selected, params = (
        ref.replay.load_data()
    )
    rows, groups, _ = ref.replay.read_pool(paths["records.jsonl"], groups, pools, labels, mapping, source_order, split_manifest)
    alignment = ref.verify_candidate_alignment(paths, groups, mapping, rows)
    with np.load(args.scores, allow_pickle=False) as values:
        meta = json.loads(str(values["metadata"]))
        pool_logits = values["logits"].astype(np.float64)
    if meta["records_sha256"] != sha(paths["records.jsonl"]) or pool_logits.shape != (len(rows),):
        raise ValueError("Cross-Encoder scores do not match the frozen candidate record")
    if not np.isfinite(pool_logits).all():
        raise ValueError("frozen comparison requires all candidates to have scores")
    logits = pool_logits[mapping]
    x75 = np.column_stack((x74, logits))
    args.output.mkdir(exist_ok=False)

    ref.write_json(args.output / "protocol.json", {
        "candidate_benchmark": "ateve-ranker-bench-v1", "historical_holdout_previous_selection": True,
        "rankWeight": 0, "model_parameters": params, "feature_order": {"x74": names, "x75": names + [FEATURE]},
        "early_stop": {"max_rounds": ref.helper.MAX_ROUNDS, "patience": ref.helper.EARLY_STOPPING, "min_delta": 0},
        "score_archive_sha256": sha(args.scores), "score_metadata": meta,
        "source_hashes": {name: sha(path) for name, path in paths.items()}, "evaluation_code_sha256": sha(Path(__file__)),
        "audit_sample_sha256": sha(args.audit_sample),
    })
    models, results, details = {}, {}, {}
    models["x74"], results["x74"], details["x74"] = ref.fit_development(
        x74, labels, groups, dev, splits, params, args.output, "x74")
    ref.verify_baseline(results["x74"], selected)
    models["x75_cross_encoder"], results["x75_cross_encoder"], details["x75_cross_encoder"] = fit_augmented(
        ref, x75, labels, groups, dev, splits, params, args.output)

    dev_frozen, dev_frozen_rows = evaluate_logits(ref.helper, groups, dev, logits)
    results["cross_encoder_only"] = {"feature_count": 1, "development_frozen": dev_frozen}
    details["cross_encoder_only"] = {"dev_frozen": dev_frozen_rows}
    for name, features in (("x74", x74), ("x75_cross_encoder", x75)):
        results[name]["holdout"], details[name]["holdout"] = ref.evaluate(models[name], features, groups, holdout, params)
    results["cross_encoder_only"]["holdout"], details["cross_encoder_only"]["holdout"] = evaluate_logits(
        ref.helper, groups, holdout, logits)
    ref.verify_baseline(results["x74"], selected)
    for name, result in results.items():
        score = result.get("oof") or result["development_frozen"]
        print(f"{name} development {score['ndcg_at_10']:.9f} holdout {result['holdout']['ndcg_at_10']:.9f}.", flush=True)

    hybrid = details["x75_cross_encoder"]
    ce = details["cross_encoder_only"]
    hybrid_vs_frozen = {}
    for hp, cp in (("oof", "dev_frozen"), ("holdout", "holdout")):
        pairs = list(zip(hybrid[hp], ce[cp], strict=True))
        if any(left["query_id"] != right["query_id"] for left, right in pairs):
            raise ValueError("hybrid and frozen score query order differs")
        hybrid_vs_frozen[hp] = ref.replay.paired(
            [a["ndcg_at_10"] for a, _ in pairs], [b["ndcg_at_10"] for _, b in pairs])
    ref.write_json(args.output / "summary.json", {
        "configs": results, "score_metadata": meta, "rankWeight": 0, "alignment": alignment,
        "paired": summarize(ref, details, args.output),
        "x75_minus_cross_encoder_only": hybrid_vs_frozen,
        "holdout_slices": score_slices(ref, details, groups, args.audit_sample),
        "logit_distribution_on_saved_pool": {"min": float(pool_logits.min()), "max": float(pool_logits.max()),
                                              "mean": float(pool_logits.mean()), "sd": float(pool_logits.std())},
    })


if __name__ == "__main__":
    main()
