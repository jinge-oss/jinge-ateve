"""Audit held-out 3/4-grade URL omissions and ordering errors at four LR shortlist depths."""
from __future__ import annotations

import argparse
import os
from collections import defaultdict
import csv
from hashlib import file_digest
import importlib.util
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
EXPERIMENTS = Path(os.environ.get("RERANK_ROOT", ".")).resolve() / "experiments"
REPLAY = EXPERIMENTS / "lr-quality-cost-20261203" / "replay.py"
LRS = ("original73", "optimized73", "original64", "optimized64", "anchor88")
KS = (3, 5, 8, 10)
GRADES = (3, 4)
GAINS = np.asarray([0, 1, 3, 7, 15], dtype=float)
WEIGHTS = 1 / np.log2(np.arange(2, 12))
MODES = ("lr_full", "gbdt_full", "gbdt_short")


def load_benchmark():
    spec = importlib.util.spec_from_file_location("error_audit_benchmark", REPLAY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Benchmark()


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write_csv(path, rows, fields=()):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else fields)
        writer.writeheader()
        writer.writerows(rows)


def load_inputs(b, lr, gbdt, split):
    expected = np.full(len(b.labels), -2, dtype=np.int8)
    if len(expected) != 30705 or len(b.dev) != 2550 or len(b.hist) != 638 or len(b.folds) != 5:
        raise ValueError("Unexpected canonical judged rows, query count or fold count")
    for fold, (_, valid) in enumerate(b.folds):
        rows = b.helper.row_indices(b.groups, b.dev[valid])
        if (expected[rows] != -2).any():
            raise ValueError("Development folds share judged candidates")
        expected[rows] = fold
    tail = b.helper.row_indices(b.groups, b.hist)
    if (expected[tail] != -2).any():
        raise ValueError("Development and historical cohorts overlap")
    expected[tail] = -1
    if (expected == -2).any():
        raise ValueError("Frozen cohorts do not cover the canonical judged rows")
    queries = b.dev if split == "dev" else b.hist
    active = b.helper.row_indices(b.groups, queries)
    scores = {}
    for path, names in ((lr, LRS), (gbdt, ("gbdt",))):
        with np.load(path, allow_pickle=False) as payload:
            np.testing.assert_array_equal(payload["fold_by_row"], expected, err_msg=str(path))
            np.testing.assert_array_equal(payload["row_indices"], np.arange(len(expected)), err_msg=str(path))
            mapping = "label_to_pool" if path == lr else "pool_row_indices"
            np.testing.assert_array_equal(payload[mapping], b.mapping, err_msg=str(path))
            for name in names:
                values = payload[name]
                if values.shape != expected.shape or not np.isfinite(values[active]).all():
                    raise ValueError(f"Unexpected active score rows for {name}")
                scores[name] = values
    return queries, expected, scores


def unique_order(order, url_indexes):
    seen, unique_rows = set(), []
    for rank, row in enumerate(order):
        url = int(url_indexes[row])
        if url not in seen:
            seen.add(url)
            unique_rows.append((rank, int(row)))
    return unique_rows


def ideal_dcg(unique_rows, grades, slots=10):
    sorted_grades = np.sort(grades[[row for _, row in unique_rows]])[::-1][:slots]
    return np.bincount(sorted_grades, weights=GAINS[sorted_grades] * WEIGHTS[:len(sorted_grades)], minlength=5)


def actual_dcg(unique_rows, grades):
    result = np.zeros(5)
    for rank, row in unique_rows:
        if rank < 10:
            grade = grades[row]
            result[grade] += GAINS[grade] * WEIGHTS[rank]
    return result


def rank_stats(unique_rows, grades, grade):
    current = [int(grades[row]) for _, row in unique_rows]
    target = [i for i, value in enumerate(current) if value == grade]
    lower = [i for i, value in enumerate(current) if value < grade]
    inversions = [(i, j) for i in target for j in lower if j < i]
    return {
        "grade_urls": len(target), "unequal_pairs": len(target) * len(lower), "inversions": len(inversions),
        "inversions_vs_below3": sum(current[j] < 3 for _, j in inversions),
        "grade_urls_below_any_lower": len({i for i, _ in inversions}),
        "grade_urls_below_below3": len({i for i, j in inversions if current[j] < 3}),
        "query_top1_below_grade": int(bool(target) and current[0] < grade),
        "query_top1_exact_grade": int(bool(target) and current[0] == grade),
        "query_top1_ge_grade": int(bool(target) and current[0] >= grade),
        "first_grade_url_rank": unique_rows[target[0]][0] + 1 if target else None,
    }


def group_pattern(grades):
    has3, has4 = np.any(grades == 3), np.any(grades == 4)
    if has3 and has4:
        return "grade3_and_grade4"
    if has3:
        return "grade3_only"
    if has4:
        return "grade4_only"
    return "neither"


def query_errors(group, grade_rows, role_scores, gbdt_scores, fold, helper, split):
    n = len(grade_rows)
    positions = np.asarray(group["source_order"])
    if not 0 < n <= 10 or len(positions) != n or len(set(positions)) != n:
        raise ValueError(f"Unexpected judged pool or source-order ties for {group['query_id']}")
    url_map, url_grades, url_ids = {}, {}, []
    for url, grade in zip(group["urls"], grade_rows, strict=True):
        if url_grades.setdefault(url, int(grade)) != grade:
            raise ValueError(f"Conflicting grades for an exact URL in {group['query_id']}")
        url_ids.append(url_map.setdefault(url, len(url_map)))
    url_ids = np.asarray(url_ids)
    direct_order = np.lexsort((positions, -gbdt_scores))
    direct_unique = unique_order(direct_order, url_ids)
    population_ideal = ideal_dcg(direct_unique, grade_rows)
    idcg = float(population_ideal.sum())
    if idcg <= 0:
        raise ValueError(f"Zero-IDCG query in the informative frozen cohort: {group['query_id']}")
    direct = actual_dcg(direct_unique, grade_rows) / idcg
    official = helper.ndcg_for_query(group, gbdt_scores)["ndcg_at_10"]
    largest_replay_error = abs(float(direct.sum()) - official)
    full_counts = np.bincount([grade_rows[row] for _, row in direct_unique], minlength=5)
    direct_stats = {grade: rank_stats(direct_unique, grade_rows, grade) for grade in GRADES}
    metadata = dict(split=split, fold=fold, query_id=group["query_id"], judged_rows=n,
                    judged_unique_urls=len(direct_unique), duplicate_judged_rows=n-len(direct_unique),
                    max_grade=int(grade_rows.max()), grade_pattern=group_pattern(grade_rows))
    records, details, grade_losses = [], {}, {}
    for role, scores in role_scores.items():
        coarse_order = np.lexsort((positions, -scores))
        coarse_unique = unique_order(coarse_order, url_ids)
        coarse_ndcg = float(actual_dcg(coarse_unique, grade_rows).sum() / idcg)
        coarse_official = helper.ndcg_for_query(group, scores)["ndcg_at_10"]
        largest_replay_error = max(largest_replay_error, abs(coarse_ndcg - coarse_official))
        coarse_stats = {grade: rank_stats(coarse_unique, grade_rows, grade) for grade in GRADES}
        for k in KS:
            kept = coarse_order[:k]
            cascade_order = direct_order[np.isin(direct_order, kept)]
            final_unique = unique_order(cascade_order, url_ids)
            output_ideal = ideal_dcg(direct_unique, grade_rows, k) / idcg
            shortlist_ideal = ideal_dcg(final_unique, grade_rows) / idcg
            final = actual_dcg(final_unique, grade_rows) / idcg
            compact_final = actual_dcg([(i, row) for i, (_, row) in enumerate(final_unique)], grade_rows) / idcg
            compact_direct = actual_dcg([(i, row) for i, (_, row) in enumerate(direct_unique)], grade_rows) / idcg
            kept_counts = np.bincount([grade_rows[row] for _, row in final_unique], minlength=5)
            all_gains = population_ideal / idcg
            capacity_loss = all_gains - output_ideal
            selection_loss, order_loss = output_ideal - shortlist_ideal, shortlist_ideal - final
            if min(capacity_loss.sum(), selection_loss.sum(), order_loss.sum()) < -1e-12:
                raise ValueError("Cascade exceeds a relevant URL-constrained oracle")
            if abs(1.-final.sum()-capacity_loss.sum()-selection_loss.sum()-order_loss.sum()) > 1e-12:
                raise ValueError("Per-grade NDCG decomposition does not add up")
            shortlist_group = dict(labels=grade_rows[kept], urls=[group["urls"][i] for i in kept],
                                   source_order=positions[kept], unjudged_pool_candidates=0)
            dcg_reference = helper.ndcg_for_query(shortlist_group, gbdt_scores[kept])["dcg_at_10"]
            largest_replay_error = max(largest_replay_error, abs(float(final.sum()) - dcg_reference / idcg))
            if k >= n:
                np.testing.assert_array_equal(cascade_order, direct_order)
                np.testing.assert_allclose(selection_loss, 0, rtol=0, atol=1e-12)
            key = role, k
            details[key] = (url_ids, positions, coarse_order, direct_order, cascade_order)
            grade_losses[key] = np.vstack((all_gains, output_ideal, shortlist_ideal, final, direct,
                                           capacity_loss, selection_loss, order_loss, compact_final-final))
            for grade in GRADES:
                total, kept_url = int(full_counts[grade]), int(kept_counts[grade])
                missed = total - kept_url
                used = rank_stats(final_unique, grade_rows, grade)
                records.append(dict(
                    **metadata, role=role, K=k, grade=grade, shortlist_rows=len(kept),
                    shortlisted_unique_urls=len(final_unique), duplicate_shortlist_rows=len(kept)-len(final_unique),
                    grade_urls=total, kept_grade_urls=kept_url, missed_grade_urls=missed,
                    missed_grade_fraction=missed/total if total else None,
                    direct_ndcg_at_10=float(direct.sum()), lr_ndcg_at_10=coarse_ndcg,
                    output_oracle_ndcg_at_10=float(output_ideal.sum()), total_capacity_loss_at_10=float(capacity_loss.sum()),
                    shortlist_oracle_ndcg_at_10=float(shortlist_ideal.sum()), cascade_ndcg_at_10=float(final.sum()),
                    total_shortlist_loss_at_10=float(selection_loss.sum()), total_rerank_loss_at_10=float(order_loss.sum()),
                    direct_grade_ndcg=float(direct[grade]), full_oracle_grade_ndcg=float(all_gains[grade]),
                    output_oracle_grade_ndcg=float(output_ideal[grade]), grade_capacity_loss=float(capacity_loss[grade]),
                    shortlist_oracle_grade_ndcg=float(shortlist_ideal[grade]), cascade_grade_ndcg=float(final[grade]),
                    grade_shortlist_loss=float(selection_loss[grade]), grade_rerank_loss=float(order_loss[grade]),
                    cascade_minus_direct_grade_ndcg=float(final[grade]-direct[grade]),
                    direct_grade_duplicate_slot_loss=float(compact_direct[grade]-direct[grade]),
                    cascade_grade_duplicate_slot_loss=float(compact_final[grade]-final[grade]),
                    **{f"{mode}_{name}": value
                       for mode, comparison in zip(MODES, (coarse_stats[grade], direct_stats[grade], used), strict=True)
                       for name, value in comparison.items()},
                ))
    return records, details, grade_losses, largest_replay_error


def strata(row):
    n = row["judged_rows"]
    depth = "01–05" if n <= 5 else "06–08" if n <= 8 else "09–10"
    yield "all", "all"
    yield "highest_grade", str(row["max_grade"])
    yield "high_grade_mix", row["grade_pattern"]
    yield "judged_depth", depth
    yield "duplicate_exact_url", "yes" if row["duplicate_judged_rows"] else "no"
    yield "target_url_count", "0" if row["grade_urls"] == 0 else "1" if row["grade_urls"] == 1 else "2_plus"


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def concentration(values):
    positive = sorted((max(0., value) for value in values), reverse=True)
    total = sum(positive)
    return fraction(sum(positive[:10]), total)


def summarize(records):
    grouped = defaultdict(list)
    for row in records:
        for category, value in strata(row):
            grouped[row["role"], row["K"], row["grade"], category, value].append(row)
    output = []
    for key, rows in sorted(grouped.items()):
        role, k, grade, category, value = key

        def total(field):
            return sum(row[field] for row in rows)

        present = [row for row in rows if row["grade_urls"]]
        total_urls, missed_urls = total("grade_urls"), total("missed_grade_urls")
        miss_queries = sum(bool(row["missed_grade_urls"]) for row in rows)
        cell = dict(split=rows[0]["split"], role=role, K=k, grade=grade, stratum=category, value=value,
                    queries=len(rows), queries_with_grade=len(present), target_urls=total_urls,
                    kept_target_urls=total("kept_grade_urls"), missed_target_urls=missed_urls,
                    missed_target_url_rate=fraction(missed_urls, total_urls),
                    macro_missed_url_rate_on_grade_queries=fraction(sum(row["missed_grade_fraction"] for row in present),
                                                                 len(present)),
                    queries_with_any_omission=miss_queries, omission_query_rate_on_grade_queries=fraction(miss_queries, len(present)),
                    duplicate_shortlist_rows=total("duplicate_shortlist_rows"),
                    top10_miss_count_share=concentration([row["missed_grade_urls"] for row in rows]),
                    top10_positive_grade_order_loss_share=concentration([row["grade_rerank_loss"] for row in rows]))
        for field in ("direct_ndcg_at_10", "lr_ndcg_at_10", "output_oracle_ndcg_at_10", "shortlist_oracle_ndcg_at_10",
                      "cascade_ndcg_at_10", "total_capacity_loss_at_10", "total_shortlist_loss_at_10",
                      "total_rerank_loss_at_10", "direct_grade_ndcg", "full_oracle_grade_ndcg", "output_oracle_grade_ndcg",
                      "shortlist_oracle_grade_ndcg", "cascade_grade_ndcg", "grade_capacity_loss",
                      "grade_shortlist_loss", "grade_rerank_loss", "cascade_minus_direct_grade_ndcg",
                      "direct_grade_duplicate_slot_loss", "cascade_grade_duplicate_slot_loss"):
            cell[f"mean_{field}"] = total(field) / len(rows)
        for mode in MODES:
            available = [row for row in rows if row[f"{mode}_grade_urls"]]
            for field in ("grade_urls", "unequal_pairs", "inversions", "inversions_vs_below3",
                          "grade_urls_below_any_lower", "grade_urls_below_below3", "query_top1_below_grade",
                          "query_top1_exact_grade", "query_top1_ge_grade"):
                cell[f"{mode}_{field}"] = total(f"{mode}_{field}")
            cell[f"{mode}_queries_with_grade"] = len(available)
            cell[f"{mode}_inversion_rate"] = fraction(cell[f"{mode}_inversions"], cell[f"{mode}_unequal_pairs"])
            cell[f"{mode}_url_below_any_lower_rate"] = fraction(cell[f"{mode}_grade_urls_below_any_lower"],
                                                             cell[f"{mode}_grade_urls"])
            cell[f"{mode}_query_top1_below_grade_rate"] = fraction(cell[f"{mode}_query_top1_below_grade"], len(available))
            cell[f"{mode}_mean_first_actual_rank"] = fraction(sum(row[f"{mode}_first_grade_url_rank"]
                                                                 for row in available), len(available))
        output.append(cell)
    return output


def select_examples(grouped, score_lookup, limit=2):
    examples, candidates = [], []
    case_rules = {
        "omission": ("missed_grade_urls", "grade_shortlist_loss"),
        "rerank_loss": ("grade_rerank_loss", "gbdt_short_inversions"),
        "top1_below": ("gbdt_short_query_top1_below_grade", "gbdt_short_inversions"),
    }
    for key, rows in sorted(grouped.items()):
        for reason, (primary, secondary) in case_rules.items():
            elig = (row for row in rows if row[primary] > 1e-12)
            order = sorted(elig, key=lambda v: (-v[primary], -v[secondary], v["query_id"]))
            for index, row in enumerate(order[:limit], 1):
                label = f"{key[0]}-k{key[1]}-g{key[2]}-{reason}-{index}"
                examples.append(dict(example=label, case_type=reason, **row))
                grades, lr, gbdt, details = score_lookup[row["query_id"]]
                url_ids, positions, coarse, fine, final = details[key[:2]]
                ranks = [{int(c): i for i, c in enumerate(seq, 1)} for seq in (coarse, fine, final)]
                final_first = {c for _, c in unique_order(final, url_ids)}
                for c in np.argsort(positions):
                    candidates.append(dict(
                        example=label, query_id=row["query_id"], role=key[0], K=key[1], target_grade=key[2],
                        candidate=f"c{int(positions[c]):03d}", url_group=f"u{int(url_ids[c]):02d}",
                        source_order=int(positions[c]), candidate_grade=int(grades[c]),
                        lr_score=float(lr[key[0]][c]), gbdt_score=float(gbdt[c]), lr_full_rank=ranks[0][c],
                        direct_gbdt_rank=ranks[1][c], retained=c in ranks[2], cascade_rank=ranks[2].get(c),
                        first_ranked_copy_of_url=c in final_first,
                    ))
    return examples, candidates


def verify_dev_audit(path, expected, split):
    if path is None:
        return
    audit = json.loads(path.read_bytes())
    if split != "historical" or audit["split"] != "dev" or audit["input_sha256"] != expected:
        raise ValueError("Historical scored inputs differ from the development audit")


def run(lr, gbdt, split, output, dev_audit):
    hashes = {"lr_scores": sha(lr), "gbdt_scores": sha(gbdt), "protocol_code": sha(Path(__file__))}
    verify_dev_audit(dev_audit, hashes, split)
    b = load_benchmark()
    indices, folds, scores = load_inputs(b, lr, gbdt, split)
    grouped, lookup, per_query = defaultdict(list), {}, []
    grade_total = defaultdict(lambda: np.zeros((9, 5)))
    max_error = 0.
    for i in indices:
        group = b.groups[i]
        start, end = group["start"], group["end"]
        grades = b.labels[start:end]
        np.testing.assert_array_equal(grades, group["labels"])
        lr_scores = {role: scores[role][start:end] for role in LRS}
        gbdt_scores = scores["gbdt"][start:end]
        table, details, losses, error = query_errors(group, grades, lr_scores, gbdt_scores,
                                                      int(folds[start]), b.helper, split)
        for key, values in losses.items():
            grade_total[key] += values
        max_error = max(max_error, error)
        per_query.extend(table)
        for row in table:
            key = row["role"], row["K"], row["grade"]
            grouped[key].append(row)
        lookup[group["query_id"]] = grades, lr_scores, gbdt_scores, details
    if max_error > 1e-12:
        raise ValueError(f"Official exact-URL NDCG replay mismatch: {max_error}")
    summary = summarize(per_query)
    examples, candidates = select_examples(grouped, lookup)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "metrics.csv", [row for row in summary if row["stratum"] == "all"])
    write_csv(output / "strata.csv", summary)
    write_csv(output / "per-query.csv", per_query)
    grade_fields = ("ideal_full_ndcg", "ideal_output_ndcg", "ideal_shortlist_ndcg", "cascade_ndcg", "direct_ndcg",
                    "capacity_loss", "shortlist_loss", "rerank_loss", "cascade_duplicate_slot_loss")
    grade_rows = [dict(split=split, role=role, K=k, grade=grade, queries=len(indices),
                       **{f"mean_{field}": float(values[i, grade]/len(indices)) for i, field in enumerate(grade_fields)})
                  for (role, k), values in sorted(grade_total.items()) for grade in range(5)]
    write_csv(output / "all-grades-loss.csv", grade_rows)
    write_csv(output / "examples.csv", examples)
    write_csv(output / "example-candidates.csv", candidates)
    audit = dict(split=split, input_sha256=hashes, canonical_benchmark_sha256=b.fingerprints,
                 judged_rows=sum(b.groups[i]["end"]-b.groups[i]["start"] for i in indices), queries=len(indices),
                 rows=len(per_query), strata_rows=len(summary), examples=len(examples),
                 largest_replay_error=max_error, grades=list(GRADES), K=list(KS),
                 dev_audit_sha256=sha(dev_audit) if dev_audit else None,
                 definition="Grade counts and inversions are per unique exact URL. Duplicates keep row positions in NDCG, K and final ranks.")
    (output / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Audited {len(indices)} {split} queries, {len(per_query)} query/role/cutoff/grade rows, "
          f"{len(examples)} anonymous cases. Archived NDCG replay error {max_error:.3g}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lr", type=Path, required=True)
    parser.add_argument("--gbdt", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "historical"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--development-audit", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.lr, args.gbdt, args.split, args.output, args.development_audit)
