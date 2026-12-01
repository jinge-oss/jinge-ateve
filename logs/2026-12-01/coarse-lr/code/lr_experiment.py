"""Train and evaluate a linear ranker on synthetic or user-supplied data."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


REQUIRED = {"fold", "query_id", "candidate_id", "relevance", "baseline_rank"}
SYNTHETIC_FEATURES = ["q_intent", "c_match", "c_quality"]


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        features = [name for name in columns if name.startswith(("q_", "c_"))]
        if not REQUIRED.issubset(columns) or not features or len(set(columns)) != len(columns):
            raise ValueError("CSV requires fold, IDs, relevance, baseline_rank and numeric features")
        return list(reader), features


def synthetic_rows():
    rng = np.random.default_rng(21)
    rows = []
    for query in range(48):
        intent = rng.choice([-1.0, 1.0])
        match, quality = rng.normal(size=(2, 12))
        latent = 1.2 * intent * match + 0.6 * quality + rng.normal(0, 0.2, 12)
        grades = np.digitize(latent, [-0.5, 0.1, 0.8, 1.5])
        baseline_order = np.argsort(-quality, kind="stable")
        for rank, candidate in enumerate(baseline_order, 1):
            rows.append(dict(
                fold="train" if query < 36 else "test",
                query_id=f"q{query}", candidate_id=f"c{candidate}",
                relevance=int(grades[candidate]), baseline_rank=rank, q_intent=intent,
                c_match="" if rng.random() < 0.04 else match[candidate],
                c_quality=quality[candidate],
            ))
    return rows, SYNTHETIC_FEATURES


def unpack(rows, features):
    groups = {"train": {}, "test": {}}
    query_folds, seen_candidates = {}, set()
    for index, row in enumerate(rows):
        fold, query, candidate = (row[key] for key in ("fold", "query_id", "candidate_id"))
        if fold not in groups or not query or not candidate:
            raise ValueError("each row needs a valid fold, query_id and candidate_id")
        if query_folds.setdefault(query, fold) != fold:
            raise ValueError(f"query {query!r} appears in both folds")
        if (query, candidate) in seen_candidates:
            raise ValueError(f"duplicate candidate {candidate!r} for query {query!r}")
        seen_candidates.add((query, candidate))
        groups[fold].setdefault(query, []).append(index)

    train, test = (list(groups[fold].values()) for fold in groups)
    if not train or not test:
        raise ValueError("both folds need at least one query")

    grades = np.asarray([int(row["relevance"]) for row in rows])
    ranks = [int(row["baseline_rank"]) for row in rows]
    if np.any(grades < 0) or any(rank < 1 for rank in ranks):
        raise ValueError("relevance must be nonnegative and baseline_rank must be positive")

    values = []
    for row in rows:
        numeric_row = []
        for name in features:
            cell = row[name]
            if cell == "":
                numeric_row.append(np.nan)
                continue
            value = float(cell)
            if not np.isfinite(value):
                raise ValueError(f"use an empty cell for missing values in {name}")
            numeric_row.append(value)
        values.append(numeric_row)
    tie_keys = [(rank, row["candidate_id"]) for rank, row in zip(ranks, rows)]
    return np.asarray(values), grades, train, test, tie_keys


def transform(values, features, train_indices, interactions):
    products = []
    for interaction in interactions:
        query_name, separator, candidate_name = interaction.partition(":")
        if (not separator or not query_name.startswith("q_") or not candidate_name.startswith("c_")
                or query_name not in features or candidate_name not in features):
            raise ValueError(f"unknown interaction {interaction!r}; use q_feature:c_feature")
        query_values = values[:, features.index(query_name)]
        candidate_values = values[:, features.index(candidate_name)]
        products.append(query_values * candidate_values)

    expanded = np.column_stack([values, *products])
    medians = []
    for column in expanded[train_indices].T:
        observed = column[~np.isnan(column)]
        medians.append(np.median(observed) if observed.size else 0.0)
    imputed = np.where(np.isnan(expanded), medians, expanded)
    return StandardScaler().fit(imputed[train_indices]).transform(imputed)


def train_pairwise(features, grades, train_groups):
    differences, targets, weights = [], [], []
    for indices in train_groups:
        pairs = [(a, b) for a, b in combinations(indices, 2) if grades[a] != grades[b]]
        if not pairs:
            continue
        weight = 1.0 / (2 * len(pairs))
        for left, right in pairs:
            if grades[left] < grades[right]:
                left, right = right, left
            difference = features[left] - features[right]
            differences.extend([difference, -difference])
            targets.extend([1, 0])
            weights.extend([weight, weight])
    if not differences:
        raise ValueError("training requires a query with two different relevance grades")
    model = LogisticRegression(fit_intercept=False, max_iter=1000)
    return model.fit(differences, targets, sample_weight=weights).coef_[0]


def evaluate(grades, test_groups, tie_keys, scores):
    baseline_ndcg, model_ndcg = [], []
    for group in test_groups:
        maximum = np.max(grades[group])
        if maximum == 0:
            continue
        k = min(10, len(group))
        discounts = np.log2(np.arange(2, k + 2))

        def dcg(order):
            # Rescale both DCGs by 2**maximum to keep large grades finite.
            gains = np.exp2(grades[order[:k]] - maximum) - np.exp2(-float(maximum))
            return np.sum(gains / discounts)

        ideal = dcg(sorted(group, key=lambda index: -grades[index]))
        baseline = sorted(group, key=lambda index: tie_keys[index])
        reranked = sorted(group, key=lambda index: (-scores[index], *tie_keys[index]))
        baseline_ndcg.append(dcg(baseline) / ideal)
        model_ndcg.append(dcg(reranked) / ideal)
    return {
        "test_queries": len(test_groups),
        "scored_test_queries": len(model_ndcg),
        "zero_idcg_test_queries": len(test_groups) - len(model_ndcg),
        "baseline_ndcg_at_10": float(np.mean(baseline_ndcg)) if baseline_ndcg else None,
        "linear_ndcg_at_10": float(np.mean(model_ndcg)) if model_ndcg else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="labeled candidate CSV; omit for synthetic data")
    parser.add_argument("--interaction", action="append", metavar="Q_FEATURE:C_FEATURE")
    args = parser.parse_args()
    rows, names = read_csv(args.csv) if args.csv else synthetic_rows()
    interactions = args.interaction or ([] if args.csv else ["q_intent:c_match"])
    values, grades, train, test, tie_keys = unpack(rows, names)
    train_indices = [index for group in train for index in group]
    features = transform(values, names, train_indices, interactions)
    coefficients = train_pairwise(features, grades, train)
    scores = features @ coefficients
    print(json.dumps(evaluate(grades, test, tie_keys, scores), indent=2))


if __name__ == "__main__":
    main()
