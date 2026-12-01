"""Run four local inference paths on a frozen benchmark partition."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import file_digest, sha256
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAINING = ROOT / "releases/ranking104-oracle-20261111/training"
REFERENCE = HERE.parent / "feature-selection74-body-evidence-20261130/reference"
MODELS = HERE.parent / "x74-ranking-diagnosis-20261130/cross-encoder/results"
TOP_K = 100
SEED = 20261116
ARMS = ("A 74", "B 74 → BGE", "C 75", "D 75 → BGE")
GRADE_GAINS = np.array([0, 1, 3, 7, 15], dtype=float)
PARTITIONS = {"train": (2550, 24532, 25385), "holdout": (638, 6173, 6360)}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_module(path):
    name = f"replay_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@dataclass
class Case:
    query_id: str
    records: list[dict]
    base: np.ndarray
    source_order: np.ndarray
    judged: np.ndarray
    labels: np.ndarray
    expected74: np.ndarray


def load_partition(names, partition):
    data = TRAINING / "data"
    manifest_path = data / "manifest.json"
    split_path = REFERENCE / "query-split.json"
    manifests = read_json(manifest_path)["outputs_sha256"]
    split = read_json(split_path)
    check(split["data_manifest_sha256"] == sha(manifest_path), "frozen data manifest mismatch")
    for name in ("records.jsonl", "groups.json", "arrays.npz"):
        check(sha(data / name) == manifests[name], f"frozen {name} hash mismatch")
    groups = read_json(data / "groups.json")
    with (data / "records.jsonl").open(encoding="utf-8") as file:
        records = [json.loads(row) for row in file]
    with np.load(data / "arrays.npz", allow_pickle=False) as values:
        base, labels, mapping = (values[k] for k in ("pool_base121", "labels", "label_to_pool"))
        source_order = values["source_order"]
        pool_source_order = values["pool_source_order"]
        base_names = values["base_feature_names"].tolist()
    # This matrix is an assertion target. The predictor only receives fresh transform outputs.
    with np.load(TRAINING / "final/features.npz", allow_pickle=False) as saved:
        columns = [saved["feature_names"].tolist().index(name) for name in names]
        expected = saved["X104"][:, columns]
    cases = []
    for group, assignment in zip(groups, split["query_assignments"], strict=True):
        check(group["query_id"] == assignment["query_id"], "query group identity mismatch")
        if assignment["split"] != partition:
            continue
        begin, end = group["pool_start"], group["pool_end"]
        scored = slice(group["start"], group["end"])
        qid = group["query_id"]
        candidates = records[begin:end]
        judged = mapping[scored] - begin
        check(judged.tolist() == group["judged_local_indices"] and np.all((judged >= 0) & (judged < len(candidates))),
              "candidate mapping mismatch")
        check(np.array_equal(source_order[scored], pool_source_order[mapping[scored]]),
              "source-order tie break mismatch")
        for candidate in candidates:
            check(candidate["query_id"] == qid == sha256(candidate["query"].encode()).hexdigest(),
                  "saved query text does not match group")
            identity = [candidate[name] for name in ("query", "candidate_id", "url", "doc_id")]
            identity += ["chunk", candidate["title"], candidate["chunk"]]
            encoded = json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()
            check(sha256(encoded).hexdigest() == candidate["identity_sha256"], "saved candidate identity mismatch")
        cases.append(Case(qid, candidates, base[begin:end], pool_source_order[begin:end], judged, labels[scored],
                          expected[scored]))
    counts = (len(cases), sum(len(c.judged) for c in cases), sum(len(c.records) for c in cases))
    check(counts == PARTITIONS[partition], "unexpected partition counts")
    return cases, base_names, sha(split_path)


class FeatureTransform:
    """Recompute serving-provider outputs using the saved 121-column input snapshot."""

    def __init__(self, names, base_names):
        final = TRAINING / "final"
        schema = read_json(final / "feature-schema.json")
        contract = read_json(final / "contract.json")
        check(schema["base121_feature_names"] == base_names, "base feature schema mismatch")
        field_by_name = {row["name"]: row for row in schema["features"]}
        self.base_columns = {}
        self.providers = {}
        self.relative = load_module(TRAINING / "serving_pool_adapter.py")
        self.base_names = base_names
        self.names = names
        for i, name in enumerate(names):
            field = field_by_name[name]
            if "base121_index" in field:
                self.base_columns[i] = field["base121_index"]
                continue
            source = field["provider"]
            if source not in self.providers:
                module = load_module(TRAINING / "provider_snapshot" / (source + ".py"))
                stats = None
                if hasattr(module, "FrozenStatistics"):
                    stats_path = final / (source + "-statistics.json")
                    check(sha(stats_path) == contract["statistics_sha256"][stats_path.name],
                          "frozen statistics mismatch")
                    stats = module.FrozenStatistics.from_dict(read_json(stats_path))
                self.providers[source] = (module, stats, [])
            self.providers[source][2].append((i, field["provider_column"]))

    def apply(self, case):
        x = np.empty((len(case.records), len(self.names)), dtype=float)
        for output, source in self.base_columns.items():
            x[:, output] = case.base[:, source]
        groups = [{"query_id": case.query_id, "start": 0, "end": len(case.records)}]
        for provider, (mod, stats, columns) in self.providers.items():
            if stats is not None:
                values, fields = mod.transform(case.records, stats)
            elif provider == "relative_extended_features":
                values, fields = self.relative.build_relative(mod, case.records, case.base, self.base_names, groups)
            else:
                values, fields = mod.build(case.records, case.base, self.base_names, groups)
            for output, source in columns:
                check(fields[source]["name"] == self.names[output], "provider column mismatch")
                x[:, output] = values[:, source]
        return x


class BGE:
    def __init__(self, args):
        argv = [str(args.bge_python), "-B", str(HERE / "bge_worker.py"), "--checkpoint", str(args.checkpoint),
                "--device", args.device, "--batch-size", str(args.batch_size)]
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")

    def recv(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("BGE local worker exited")
        return json.loads(line)

    def score(self, records, indices):
        row = {"query": records[0]["query"], "chunks": [records[i]["chunk"] for i in indices]}
        self.proc.stdin.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        reply = self.recv()
        scores = np.asarray(reply.pop("logits"), dtype=float)
        check(reply["pairs"] == len(indices) and scores.shape == (len(indices),) and np.isfinite(scores).all(),
              "BGE candidate scores are invalid")
        return scores, reply

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()


def since(start):
    return (perf_counter() - start) * 1000


def score_arm(case, arm, features, boosters, bge):
    first_stage_starts = perf_counter()
    x74 = features.apply(case)
    feature_ms = since(first_stage_starts)
    bge_scores = None
    bge_wall_ms = 0.0
    bge_timing = {"pairs": 0, "tokenize_ms": 0.0, "inference_ms": 0.0, "max_length_hits": 0}
    input_matrix = x74
    if arm in (2, 3):
        started = perf_counter()
        bge_scores, bge_timing = bge.score(case.records, range(len(case.records)))
        bge_wall_ms = since(started)
        input_matrix = np.column_stack((x74, bge_scores))
    started = perf_counter()
    score = boosters[int(arm >= 2)].predict(input_matrix, raw_score=True, num_threads=6)
    gbdt_ms = since(started)
    check(np.isfinite(score).all(), "GBDT produced invalid scores")
    first = np.lexsort((case.source_order, -score))[:TOP_K]
    first_ms = since(first_stage_starts)
    final = first
    if arm in (1, 3):
        # Make the original candidate position the same tie-break in both BGE paths.
        retained = np.sort(first)
        if arm == 1:
            started = perf_counter()
            logits, bge_timing = bge.score(case.records, retained)
            bge_wall_ms = since(started)
        else:
            logits = bge_scores[retained]
        final = retained[np.lexsort((case.source_order[retained], -logits))]
    final_ms = since(first_stage_starts)
    np.testing.assert_allclose(x74[case.judged], case.expected74, rtol=0, atol=1e-10, equal_nan=True)
    return {
        "arm": ARMS[arm], "top100": first.tolist(), "final": final.tolist(),
        "initial_ms": first_ms, "total_ms": final_ms, "feature_projection_and_transform_ms": feature_ms,
        "gbdt_ms": gbdt_ms, "bge_ipc_and_scoring_ms": bge_wall_ms, "bge": bge_timing,
    }


def ndcg(case, order):
    labels = dict(zip(case.judged.tolist(), case.labels.tolist(), strict=True))
    gains = {}
    for i, grade in labels.items():
        url = case.records[i]["url"]
        value = GRADE_GAINS[grade]
        check(url not in gains or gains[url] == value, "conflicting labels for the same exact URL")
        gains[url] = value
    ideal = sorted(gains.values(), reverse=True)[:10]
    denominator = sum(g / np.log2(rank + 2) for rank, g in enumerate(ideal))
    check(denominator > 0, "non-positive IDCG in frozen partition")
    seen = set()
    actual = 0.0
    for rank, i in enumerate([i for i in order if i in labels][:10]):
        url = case.records[i]["url"]
        if url not in seen:
            actual += gains[url] / np.log2(rank + 2)
            seen.add(url)
    return float(actual / denominator)


def summarize(by_arm):
    def quantiles(rows, key):
        return dict(zip(("p50", "p95", "p99"), np.percentile([r[key] for r in rows], [50, 95, 99]).tolist()))

    return {arm: {
        "queries": len(rows),
        "initial_ndcg_at_10": float(np.mean([r["initial_ndcg_at_10"] for r in rows])),
        "final_ndcg_at_10": float(np.mean([r["final_ndcg_at_10"] for r in rows])),
        "initial_ms": quantiles(rows, "initial_ms"), "total_ms": quantiles(rows, "total_ms"),
        "feature_projection_and_transform_ms": quantiles(rows, "feature_projection_and_transform_ms"),
        "gbdt_ms": quantiles(rows, "gbdt_ms"),
        "bge_ipc_and_scoring_ms": quantiles(rows, "bge_ipc_and_scoring_ms"),
        "bge_pairs": sum(r["bge"]["pairs"] for r in rows),
    } for arm, rows in by_arm.items()}


def emit_report(out, protocol, by_arm):
    metrics = summarize(by_arm)
    write_json(out / "summary.json", {"protocol": protocol, "arms": metrics})
    lines = [
        "# 74/75 与 Top 100 后排离线计时", "",
        f"完成 {protocol['measured_queries']} 个{'训练回测' if protocol['partition'] == 'train' else '留出'} query。"
        "每次从已保存的候选池开始计时。",
        f"实际每 query 最多 {protocol['max_pool_depth']} 个候选，超过 100 条的 query 数为 "
        f"{protocol['queries_above_100']}。", "",
        "74 列中 64 列取自保存的基础信号，10 列按冻结特征实现重算。"
        "BGE 在每个策略各自的计时路径内现场推理。D 组复用同次请求的 BGE 分数。", "",
        "延迟单位为 ms，按 P50 / P95 / P99 报告累计值。召回网络、线上特征服务和响应发送在回放范围之外。", "",
        "| 方案 | 初排后 NDCG@10 | 初排累计 ms | 最终 NDCG@10 | 最终累计 ms |",
        "|---|---:|---:|---:|---:|",
    ]
    def fmt(value):
        return " / ".join(f"{value[key]:.2f}" for key in ("p50", "p95", "p99"))
    for arm in ARMS:
        row = metrics[arm]
        lines.append(f"| {arm} | {row['initial_ndcg_at_10']:.6f} | {fmt(row['initial_ms'])} | "
                     f"{row['final_ndcg_at_10']:.6f} | {fmt(row['total_ms'])} |")
    (out / "结果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def main():
    import lightgbm as lgb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bge-python", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--partition", choices=tuple(PARTITIONS), default="holdout")
    parser.add_argument("--limit", type=int, help="Use fewer than the full partition for a smoke run")
    args = parser.parse_args()
    total = PARTITIONS[args.partition][0]
    limit = total if args.limit is None else args.limit
    if not 1 <= limit <= total or args.batch_size < 1:
        parser.error(f"limit must be 1–{total}, batch size must be positive")
    out = args.output.resolve()
    check(out.is_relative_to(HERE), "output must stay in the experiment directory")
    names = read_json(REFERENCE / "feature-names.json")
    cases, base_names, split_sha = load_partition(names, args.partition)
    cases = cases[:limit]
    transformer = FeatureTransform(names, base_names)
    paths = [MODELS / "x74-development.txt", MODELS / "x75_cross_encoder-development.txt"]
    boosters = [lgb.Booster(model_file=str(path)) for path in paths]
    check([model.num_feature() for model in boosters] == [74, 75], "wrong model input sizes")
    check(len(transformer.base_columns) == 64, "feature provenance changed")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (out / "per-query.jsonl").touch(mode=0o600)
    device = BGE(args)
    try:
        bge_config = device.recv()
        check(bge_config["status"] == "ready", "BGE worker failed warmup")
        warm_count = min(3, len(cases))
        for case in cases[:warm_count]:
            score_arm(case, 3, transformer, boosters, device)
        protocol = {
            "partition": args.partition, "measured_queries": len(cases), "frozen_partition_queries": total,
            "judged_candidates": sum(len(c.judged) for c in cases),
            "pool_candidates": sum(len(c.records) for c in cases),
            "max_pool_depth": max(len(c.records) for c in cases),
            "queries_above_100": sum(len(c.records) > TOP_K for c in cases),
            "top_k": TOP_K, "rankWeight": 0, "split_sha256": split_sha,
            "model_sha256": {path.name: sha(path) for path in paths},
            "feature_names": names, "archived_base_columns": list(transformer.base_columns),
            "recomputed_columns": [name for i, name in enumerate(names) if i not in transformer.base_columns],
            "bge": bge_config, "warmup_queries": warm_count, "concurrency": 1,
            "hardware_architecture": platform.machine(), "os": platform.platform(), "seed": SEED,
            "time_boundary": "in-memory offline candidates through ranked output; excludes recall and label evaluation",
            "pair_cache": "none across arms or queries; D reuses same-call logits for final sorting",
        }
        write_json(out / "protocol.json", protocol)
        rng = np.random.default_rng(SEED)
        by_arm = defaultdict(list)
        with (out / "per-query.jsonl").open("a", encoding="utf-8") as log:
            for case_no, case in enumerate(cases, 1):
                rows = {arm.item(): score_arm(case, arm, transformer, boosters, device) for arm in rng.permutation(4)}
                check(rows[0]["top100"] == rows[1]["top100"] and rows[2]["top100"] == rows[3]["top100"],
                      "shared initial ranking does not match")
                if len(case.records) <= TOP_K:
                    check(rows[1]["final"] == rows[3]["final"], "equal BGE inputs produced different rankings")
                for arm, row in sorted(rows.items()):
                    row.update(query_id=case.query_id, pool_size=len(case.records), judged=len(case.judged),
                               initial_ndcg_at_10=ndcg(case, row["top100"]), final_ndcg_at_10=ndcg(case, row["final"]))
                    for key in ("top100", "final"):
                        row[key] = [case.records[i]["identity_sha256"] for i in row[key]]
                    by_arm[ARMS[arm]].append(row)
                    log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                log.flush()
                if case_no == 1 or case_no % 100 == 0 or case_no == len(cases):
                    print(f"{case_no}/{len(cases)} queries, four paths timed and checked", flush=True)
        emit_report(out, protocol, by_arm)
    finally:
        device.close()


if __name__ == "__main__":
    main()
