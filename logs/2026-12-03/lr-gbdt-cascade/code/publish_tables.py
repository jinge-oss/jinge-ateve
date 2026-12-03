"""Build the six public tables from the two frozen evaluation partitions."""
import argparse
import csv
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def choose(row, fields):
    return {field: row[field] for field in fields.split()}


def publish(source, out):
    out.mkdir(exist_ok=False, parents=True)
    summary = read(source / "comparison/by-model.csv")
    if len(summary) != 40 or len({(r["split"], r["K"], r["role"]) for r in summary}) != 40:
        raise ValueError("Expected twenty unique cascade configurations in each partition")
    by_key = {(r["split"], r["K"], r["role"]): r for r in summary}
    write(out / "cascade-by-model.csv", [choose(r, "split queries K role selected_on_dev rank ndcg gbdt_rows recall_ge3") for r in summary])
    controls, losses, pool = [], [], []
    for split, folder in (("dev", "development"), ("historical", "historical")):
        for row in read(source / folder / "contrasts.csv"):
            base = by_key[split, row["K"], row["role"]]
            ref = row["reference"]
            if ref in ("source_then_gbdt", "gbdt_at_k", "lr_only", "full_gbdt"):
                controls.append(dict(split=split, reference_ndcg=base[ref], cascade_ndcg=base["ndcg"], **row))
            elif ref == "ranking_loss_minus_selection_loss":
                info = choose(base, "split K role queries selected_on_dev ndcg capacity_loss selection_loss ranking_loss")
                for name in ("delta", "ci95_low", "ci95_high"):
                    info["ranking_minus_selection_" + name] = row[name]
                losses.append(info)
        for row in read(source / "pool-check" / folder / "metrics.csv"):
            if row["subset"] == "all":
                pool.append(dict(split=split, **row))
    write(out / "controls.csv", controls)
    write(out / "loss-breakdown.csv", losses)
    write(out / "pool-sensitivity.csv", pool)
    write(out / "high-grade-errors.csv", read(source / "errors/capacity-counts.csv"))
    case_names = {"optimized64-k5-g4-omission-1": "H1", "anchor88-k8-g4-rerank_loss-1": "H2"}
    examples = []
    for row in read(source / "errors/historical-results/example-candidates.csv"):
        if row["example"] in case_names:
            info = choose(row, "role K candidate url_group source_order candidate_grade lr_score gbdt_score lr_full_rank direct_gbdt_rank retained cascade_rank")
            examples.append(dict(case=case_names[row["example"]], split="historical", **info))
    if {r["case"] for r in examples} != set(case_names.values()):
        raise ValueError("Expected both published error cases")
    write(out / "case-examples.csv", examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    publish(args.source, args.out)
