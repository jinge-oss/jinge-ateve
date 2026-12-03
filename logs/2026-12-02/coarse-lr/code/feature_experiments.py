"""Ablate each reverse title/body gap and test one development-selected bidirectional gap."""

from __future__ import annotations

import argparse
import os
import csv
import importlib.util
from pathlib import Path
import sys
import subprocess

import numpy as np
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
ARCHIVE = Path(os.environ.get("RERANK_ROOT", ".")).resolve() / "experiments/lr-90-followup-20261202/gaps"
REVERSE = "reverse_gaps"


def load_gap_experiment():
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("archived_gap_experiment", ARCHIVE / "run_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_archived_scores(controls):
    scores = {}
    with (ARCHIVE / "results" / "per-query.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            name = row["configuration"]
            if name in controls:
                lookup = scores.setdefault((name, row["split"]), {})
                query = row["query_id"]
                if query in lookup:
                    raise ValueError("Duplicate query in the archived control")
                lookup[query] = float(row["ndcg_at_10"])
    return scores


def check_query_scores(observed, expected):
    by_query = {row["query_id"]: row["ndcg_at_10"] for row in observed}
    if by_query.keys() != expected.keys() or len(by_query) != len(observed):
        raise ValueError("Archived and rerun control query cohorts differ")
    np.testing.assert_array_equal(list(by_query.values()), [expected[query] for query in by_query])


def run(output):
    if output.exists():
        raise FileExistsError(output)
    archive = load_gap_experiment()
    previous = archive.load_previous()
    compact = previous.load_compact()
    prior = compact.load_prior()
    frozen = prior.load_frozen()
    (pairwise, reference, paths, groups, pool_groups, labels, mapping, x104, pool104,
     _, names104, development, historical, splits) = frozen.load_inputs()
    helper = reference.helper
    archive_path = ARCHIVE / "results" / "summary.json"
    sparse_summary_path = compact.PRIOR / "results" / "summary.json"
    sparse_model_path = compact.PRIOR / "results" / f"{prior.SPARSE}-model.json"
    archive_summary = reference.read_json(archive_path)
    sparse_summary = reference.read_json(sparse_summary_path)
    sparse_model = reference.read_json(sparse_model_path)
    digests = {name: helper.sha256(path) for name, path in paths.items()}
    if archive_summary["benchmark_sha256"] != digests or sparse_summary["input_sha256"] != digests:
        raise ValueError("The benchmark fingerprint differs from the original gap experiment")
    if sparse_summary["results"][prior.SPARSE]["model_sha256"] != helper.sha256(sparse_model_path):
        raise ValueError("The final Elastic Net support fingerprint differs")
    fold_contracts = next(row["folds"] for row in sparse_summary["elastic_net_grid"]
                          if row["lambda_fraction"] == compact.FRACTION)
    support_by_fold = []
    for fold, ((train_pos, valid_pos), contract) in enumerate(zip(splits, fold_contracts, strict=True)):
        train, valid = development[train_pos], development[valid_pos]
        if contract["fold"] != fold or contract["training_queries"] != len(train):
            raise ValueError("Fold support does not match the frozen query split")
        support = compact.support_columns(names104, contract["feature_names"], contract)
        support_by_fold.append((train, valid, support))
    final_support = compact.support_columns(names104, sparse_model["feature_names"], sparse_model["feature_selection"])
    if len(final_support) != 84:
        raise ValueError("The expected compact refit has 84 raw inputs")

    controls = (archive.CONTROL, archive.GAPS90, REVERSE)
    arms = {name: archive.ARMS[name] for name in controls}
    reverse_names = dict(zip(archive.CHANNELS, arms[REVERSE], strict=True))
    positive_names = dict(zip(archive.CHANNELS, archive.POSITIVE_GAPS, strict=True))
    ablations = {channel: f"without_reverse_{channel}_gap" for channel in reverse_names}
    for channel, arm in ablations.items():
        arms[arm] = tuple(name for name in reverse_names.values() if name != reverse_names[channel])
    contract = archive.form_contract(previous)
    operands = dict(zip(names104, pool104.T, strict=True))
    derived_names = [*reverse_names.values(), *positive_names.values()]
    derived = {name: archive.derive_feature(contract[name], operands) for name in derived_names}
    interaction_names = [row["name"] for row in prior.INTERACTIONS]
    names = [*names104, *interaction_names, *derived]
    index = {name: i for i, name in enumerate(names)}
    pool = np.column_stack((pool104, prior.interaction_columns(pool104, names104), *derived.values()))
    judged = pool[mapping]
    if len(index) != len(names) or np.isinf(pool).any():
        raise ValueError("The gap design matrix has duplicate names or infinities")
    np.testing.assert_array_equal(judged[:, :len(names104)], x104)

    interaction_columns = [index[name] for name in interaction_names]
    archived_scores = read_archived_scores(controls)
    details = {}
    totals = {}

    def columns_for(support, arm):
        return [*support, *interaction_columns, *(index[name] for name in arms[arm])]

    def fit(arm, support, train):
        columns = columns_for(support, arm)
        training = pairwise.make_training_data(helper, judged[:, columns], labels, groups, train)
        return columns, pairwise.fit(training, prior.CONFIG, prior.C, helper.SEED)

    def evaluate(arm, split, queries, scores):
        metric, records = previous.query_metrics(helper, groups, queries, mapping, scores, arm, split)
        if arm in controls:
            check_query_scores(records, archived_scores[arm, split])
        totals[arm, split] = metric["ndcg_at_10"]
        details[arm, split] = records

    dev_rows = helper.row_indices(pool_groups, development)
    history_rows = helper.row_indices(pool_groups, historical)

    def fit_folds(configurations):
        out_of_fold = {name: np.full(len(pool), np.nan) for name in configurations}
        for fold, (train, valid, support) in enumerate(support_by_fold):
            rows = helper.row_indices(pool_groups, valid)
            for name, scores in out_of_fold.items():
                columns, model = fit(name, support, train)
                prior.save_oof(scores, rows, pairwise.make_predictor(model)(pool[np.ix_(rows, columns)]))
            print(f"Completed fold {fold + 1}/{len(splits)} for {len(configurations)} configurations.", flush=True)
        for name, scores in out_of_fold.items():
            if not np.isfinite(scores[dev_rows]).all() or not np.isnan(scores[history_rows]).all():
                raise ValueError("Out-of-fold scores must cover precisely the development pool")
            evaluate(name, "oof", development, scores)

    fit_folds(arms)
    drops = {channel: totals[REVERSE, "oof"] - totals[arm, "oof"] for channel, arm in ablations.items()}
    chosen = max(drops, key=drops.get)
    bidirectional = f"bidirectional_{chosen}"
    selection = {
        "metric": "Development out-of-fold query-macro NDCG@10",
        "rule": "Largest full reverse score minus ablation score. Ties follow predeclared bigram, semantic, entity order.",
        "ablation_oof_drop": drops, "channel": chosen, "any_positive_drop": any(drop > 0 for drop in drops.values()),
        "locked_bidirectional_arm": bidirectional,
        "oof_ndcg_at_10_before_bidirectional": {name: totals[name, "oof"] for name in arms},
    }
    output.mkdir(parents=True)
    helper.write_json(output / "development-lock.json", selection)
    print(f"Locked channel {chosen} from ablations before fitting the bidirectional arm.", flush=True)
    arms[bidirectional] = (*arms[REVERSE], positive_names[chosen])
    fit_folds((bidirectional,))

    check_max_errors = {}
    metrics = []
    for arm in arms:
        columns, model = fit(arm, final_support, development)
        feature_names = [names[column] for column in columns]
        values = pool[:, columns]
        scores = pairwise.make_predictor(model)(values)
        if not np.isfinite(scores).all():
            raise ValueError("Refit candidate scores are not finite")
        if arm in controls:
            saved = reference.read_json(ARCHIVE / "results" / f"{arm}-model.json")
            if saved["feature_names"] != feature_names:
                raise ValueError("The archive and new model feature orders differ")
            expected = pairwise.make_predictor(saved)(values)
            np.testing.assert_allclose(scores, expected, **compact.SCORE_TOLERANCE)
            check_max_errors[arm] = float(np.max(np.abs(scores - expected)))
        helper.write_json(output / f"{arm}-model.json", {
            "name": arm, "feature_names": feature_names, "C": prior.C,
            "pair_weighting": prior.CONFIG, "interactions": prior.INTERACTIONS,
            "added_features": {name: contract[name] for name in arms[arm]}, **model,
        })
        evaluate(arm, "train", development, scores)
        evaluate(arm, "historical_test", historical, scores)
        print(f"{arm}: OOF {totals[arm, 'oof']:.9f}, historical {totals[arm, 'historical_test']:.9f}.", flush=True)

    for arm in arms:
        row = {"configuration": arm, "features": len(columns_for(final_support, arm))}
        for split in archive.SPLITS:
            row[f"{split}_ndcg_at_10"] = totals[arm, split]
            if split == "train":
                continue
            for control, name in zip(controls, ("87", "90", "reverse90"), strict=True):
                delta, low, high = previous.paired_change(details[arm, split], details[control, split], helper.SEED)
                row[f"{split}_delta_vs_{name}"] = delta
                row[f"{split}_ci95_low_vs_{name}"] = low
                row[f"{split}_ci95_high_vs_{name}"] = high
        metrics.append(row)
    previous.write_csv(output / "metrics.csv", metrics)
    previous.write_csv(output / "per-query.csv", [
        row for arm in arms for split in archive.SPLITS for row in details[arm, split]
    ])
    helper.write_json(output / "summary.json", {
        "benchmark_sha256": digests, "folds": len(support_by_fold),
        "development_queries": len(development), "historical_test_queries": len(historical),
        "C": prior.C, "pair_weighting": prior.CONFIG, "selection": selection,
        "archived_refit_max_abs_score_difference": check_max_errors, "metrics": metrics,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    pruning = {
        "boundary-pruning": "lr-91-boundary-pruning-20261202/importance",
        "coefficient-sweep": "lr-x88-to-74-20261203/coefficients",
        "single-ablation": "lr-x88-to-74-20261203/singles",
        "group-ablation": "lr-x88-to-74-20261203/combinations",
    }
    parser.add_argument("--stage", default="gaps", choices=("gaps", *pruning))
    args = parser.parse_args()
    output = args.output.resolve()
    if args.stage == "gaps":
        with threadpool_limits(limits=1):
            run(output)
    else:
        script = ARCHIVE.parents[1] / pruning[args.stage] / "run_experiment.py"
        subprocess.run([sys.executable, "-B", str(script), "--output", str(output)], check=True)
