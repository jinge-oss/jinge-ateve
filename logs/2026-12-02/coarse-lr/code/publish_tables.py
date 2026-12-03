"""Export LR metrics for the frozen 2,550/638 benchmark and the five cascade manifests."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path


SPLITS = {"oof": 2550, "historical_test": 638}
ROLES = ("original73", "optimized73", "original64", "optimized64", "anchor88")


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect(path, date, stage, *, configuration="configuration", width=None, raw=None):
    rows = []
    for src in read(path):
        split = src["split"]
        if split not in SPLITS:
            continue
        if int(src["queries"]) != SPLITS[split]:
            raise ValueError(f"Wrong partition count in {path}")
        rows.append(dict(date=date, stage=stage, branch=src.get("branch", ""), configuration=src[configuration],
                         split=split, queries=SPLITS[split], width=src.get(width, ""), raw_inputs=src.get(raw, ""),
                         ndcg_at_10=src["ndcg_at_10"]))
    return rows


def wide_metrics(path, date, stage, raw_by_config=None):
    output = []
    for src in read(path):
        for split, n in SPLITS.items():
            score = src[split + "_ndcg_at_10"]
            if score:
                name = src["configuration"]
                output.append(dict(date=date, stage=stage, branch="", configuration=name, split=split, queries=n,
                                   width=src.get("feature_count") or src.get("features") or src.get("final_scoring_columns"),
                                   raw_inputs=(raw_by_config or {}).get(name, ""), ndcg_at_10=score))
    return output


def native_names(model):
    derived = dict(model["added_features"])
    derived.update({r["name"]: r for r in model["interactions"]})
    return sorted({operand for name in model["feature_names"] for operand in derived.get(name, {"inputs": [name]})["inputs"]})


def without_source_paths(value):
    if isinstance(value, dict):
        return {k: without_source_paths(v) for k, v in value.items() if k != "source"}
    if isinstance(value, list):
        return [without_source_paths(v) for v in value]
    return value


def publish(root, out):
    exp = root / "experiments"
    out.mkdir(parents=True, exist_ok=False)
    dec2, dec3 = "2026-12-02", "2026-12-03"
    reverse = exp / "lr-reverse90-followup-20261202/results"
    gap_inputs = {p.name.removesuffix("-model.json"): len(native_names(json.loads(p.read_text())))
                  for p in reverse.glob("*-model.json")}
    gaps = wide_metrics(reverse / "metrics.csv", dec2, "reverse_ablation", gap_inputs)
    early = collect(exp/"lr-87-followup-20261202/comparison.csv", dec2, "lr87")
    next90 = collect(exp/"lr-90-followup-20261202/comparison.csv", dec2, "lr90")
    next91 = collect(exp/"lr-91-followup-20261202/comparison/metrics.csv", dec2, "lr91")
    pruning = collect(exp/"lr-91-boundary-pruning-20261202/comparison/metrics.csv", dec2, "boundary_pruning", width="final_scoring_columns")
    near = exp/"lr-x88-to-74-20261203"
    for stage in ("coefficients", "singles", "combinations"):
        pruning.extend(wide_metrics(near/stage/"results/metrics.csv", dec3, stage))
    addbacks = collect(near/"supplementary/near74-results/metrics.csv", dec3, "near74", configuration="role", width="width", raw="raw_x104_inputs")
    pruning += addbacks + collect(exp/"lr-quality-cost-20261203/delivery/comparison.csv", dec3, "quality_cost", configuration="candidate", width="scoring_features", raw="raw_x104_inputs")
    frozen = exp/"lr-fixed73-64-training-20261203/delivery"
    training = collect(exp/"lr-fixed73-64-training-20261203/validation/metrics.csv", dec3, "fixed_mask_training", width="width")
    write(out/"feature-ablations.csv", [r for r in early + next90 if r["branch"] not in ("model", "training")] + gaps + [r for r in next91 if r["branch"] == "pruning"])
    write(out/"feature-pruning.csv", pruning)
    write(out/"training-comparison.csv", [r for r in early + next90 + next91 if r["branch"] in ("model", "training")] + training)
    manifest = json.loads((frozen/"manifest.json").read_text())
    models = {}
    for role in ROLES:
        entry = manifest[role]
        blob = (frozen/entry["model"]).read_bytes()
        assert sha256(blob).hexdigest() == entry["sha256"]
        model = json.loads(blob)
        models[role] = dict(configuration=entry["configuration"], width=entry["width"], raw_inputs=native_names(model),
                            features=model["feature_names"], fold_features=entry["oof_masks"],
                            training=without_source_paths(entry["training"]), model_sha256=entry["sha256"])
        assert len(model["feature_names"]) == entry["width"]
    (out/"frozen-models.json").write_text(json.dumps(models, ensure_ascii=False, indent=2) + "\n")
    standalone = collect(exp/"lr-gbdt-oof-diagnosis-20261203/lr/results/metrics.csv", dec3, "frozen")
    summary = []
    def add(rows, configuration, name, recipe, width=None, raw=None):
        selected = {r["split"]: r for r in rows if r["configuration"] == configuration}
        if set(selected) != set(SPLITS):
            raise ValueError(f"Missing scores for {name}")
        dev, hist = selected["oof"], selected["historical_test"]
        summary.append(dict(date=dev["date"], name=name, configuration=configuration, width=width or dev["width"],
                            raw_inputs=raw or dev["raw_inputs"], recipe=recipe,
                            dev_oof_ndcg=dev["ndcg_at_10"], historical_ndcg=hist["ndcg_at_10"]))
    for key in ("x87_baseline","title_body_gap_bundle","reverse_gaps","bidirectional_semantic"):
        add(gaps, key, key, "equal C=10")
    add(pruning, "x91_high_boundary_c0p1", "boundary91", "grade3 crossing x4 C=0.1", 91, 87)
    add(pruning, "x88_high_boundary_c0p1", "drop_pool88", "grade3 crossing x4 C=0.1", 88, 84)
    for key, name in (("x80","coefficient80"),("old_group74","group74"),("old_recursive74","recursive74"),
                      ("x74_fixed","addback74"),("x74_tuned","addback74_tuned")):
        add(addbacks, key, name, "grade3 crossing x4 C=" + ("0.3" if key == "x74_tuned" else "0.1"))
    for role in ROLES:
        m = models[role]
        add(standalone, role, role, m["configuration"], m["width"], len(m["raw_inputs"]))
    write(out/"lr-summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    publish(args.workspace, args.output)
