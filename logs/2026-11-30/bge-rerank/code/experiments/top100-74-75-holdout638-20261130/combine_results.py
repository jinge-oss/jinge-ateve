"""Recompute full-population scores and percentiles from the two measured splits."""

from collections import defaultdict
import json

from run_replay import ARMS, HERE, PARTITIONS, REFERENCE, check, read_json, sha, summarize, write_json


def load_measured_split(path, partition, expected_ids):
    protocol = read_json(path / "protocol.json")
    count, judged, pool = PARTITIONS[partition]
    check(
        (protocol["measured_queries"], protocol["judged_candidates"], protocol["pool_candidates"])
        == (count, judged, pool),
        f"{partition} replay is incomplete",
    )
    paired = defaultdict(dict)
    with (path / "per-query.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            qid, arm = row["query_id"], row["arm"]
            check(qid in expected_ids and arm in ARMS and arm not in paired[qid], "unexpected measured row")
            paired[qid][arm] = row
    check(paired.keys() == expected_ids and all(set(rows) == set(ARMS) for rows in paired.values()),
          f"{partition} replay does not cover the frozen queries")
    return protocol, {arm: [rows[arm] for rows in paired.values()] for arm in ARMS}


def table(header, measurements):
    lines = [
        f"## {header}", "",
        "| 方案 | 初排后 NDCG@10 | 初排累计耗时（ms） | 最终 NDCG@10 | 最终累计耗时（ms） |",
        "|---|---:|---:|---:|---:|",
    ]

    def fmt(times):
        return " / ".join(f"{times[key]:.2f}" for key in ("p50", "p95", "p99"))

    for arm, row in measurements.items():
        lines.append(f"| {arm} | {row['initial_ndcg_at_10']:.6f} | {fmt(row['initial_ms'])} | "
                     f"{row['final_ndcg_at_10']:.6f} | {fmt(row['total_ms'])} |")
    return lines


def main():
    split_path = REFERENCE / "query-split.json"
    assignment = read_json(split_path)["query_assignments"]
    ids = {part: {row["query_id"] for row in assignment if row["split"] == part} for part in PARTITIONS}
    dev_path, held_path = HERE / "development", HERE / "results"
    p_dev, dev = load_measured_split(dev_path, "train", ids["train"])
    p_held, held = load_measured_split(held_path, "holdout", ids["holdout"])
    for key in ("split_sha256", "model_sha256", "feature_names", "archived_base_columns", "recomputed_columns",
                "top_k", "rankWeight", "bge", "time_boundary", "pair_cache", "concurrency",
                "hardware_architecture", "os", "seed", "warmup_queries"):
        check(p_dev[key] == p_held[key], f"{key} differs between split measurement protocols")
    check(p_dev["split_sha256"] == sha(split_path) and not ids["train"].intersection(ids["holdout"]),
          "invalid frozen partition provenance")
    full = {arm: dev[arm] + held[arm] for arm in ARMS}
    measures = {"training": summarize(dev), "holdout": summarize(held), "full": summarize(full)}
    out = HERE / "combined"
    out.mkdir(exist_ok=False)
    write_json(out / "summary.json", {
        "splits": measures,
        "source_sha256": {str((p / "per-query.jsonl").relative_to(HERE)): sha(p / "per-query.jsonl")
                          for p in (dev_path, held_path)},
        "aggregation": "query-macro means and percentiles over the union of per-query observations",
    })
    lines = [
        "# 638 留出实验的训练集与全集补充结果", "",
        "训练回测使用 2,550 个已参与两个 GBDT 拟合的 query。全集合并训练回测和原 638 个留出 query，"
        "按 3,188 个 query 的逐条记录重新计算分数和延迟分位数。两边均为固定权重推理。", "",
        "延迟按 P50 / P95 / P99 列出，从本地候选池就绪开始计时。"
        "74 列中 10 列重新计算，64 列取保存的基础值，BGE 在每条计时路径现场执行。", "",
        *table("训练回测（2,550 个 query）", measures["training"]), "",
        *table("全集（3,188 个 query）", measures["full"]), "",
        "各候选池最多 10 条，Top 100 会保留整池，因此 B/D 的最终排序完全一致。", "",
    ]
    (out / "训练集与全集结果.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
