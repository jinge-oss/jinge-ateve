"""Evaluate the two locked pipeline stages on judged groups and decompose losses against a fixed ideal."""
import argparse
import os
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("RERANK_ROOT", ".")).resolve()
DATA = ROOT / "releases/ranking104-oracle-20261111/training/data"
SPLIT_FILE = ROOT / "experiments" / "feature-selection74-body-evidence-20261130/reference/query-split.json"
PROTOCOL = HERE / "protocol.json"
RULE = json.loads(PROTOCOL.read_bytes())
ROLES = RULE["roles"]
BUDGETS = RULE["K"]
DISCOUNTS = 1 / np.log2(2 + np.arange(10))
GAINS = np.array([0., 1., 3., 7., 15.])
FIELDS = ("ndcg", "capacity_loss", "selection_loss", "ranking_loss", "full_gbdt", "gbdt_at_k",
          "source_then_gbdt", "lr_only", "shortlist_ceiling", "ideal_at_k", "recall_ge3",
          "gbdt_rows", "n_judged", "shortlist_binds")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def score_archive(path, fields, expected_fold, mapping):
    with np.load(path, allow_pickle=False) as a:
        np.testing.assert_array_equal(a["row_indices"], np.arange(len(mapping)))
        np.testing.assert_array_equal(a["fold_by_row"], expected_fold)
        map_key = "label_to_pool" if "label_to_pool" in a else "pool_row_indices"
        np.testing.assert_array_equal(a[map_key], mapping)
        result = {field: a[field] for field in fields}
    if any(vals.shape != expected_fold.shape or not np.isfinite(vals).all() for vals in result.values()):
        raise ValueError(f"Invalid mapped predictions in {path}")
    return result


def inputs(partition, lr_path, fine_path):
    split = json.loads(SPLIT_FILE.read_bytes())["query_assignments"]
    groups = json.loads((DATA / "groups.json").read_bytes())
    with np.load(DATA / "arrays.npz", allow_pickle=False) as a:
        mapping, labels, source = a["label_to_pool"], a["labels"], a["source_order"]
    with (DATA / "records.jsonl").open() as f:
        identities = [(r["query_id"], r["url"]) for r in map(json.loads, f)]
    folds = np.full(len(mapping), -2, int)
    cases = []
    for index, (group, s) in enumerate(zip(groups, split, strict=True)):
        qid = group["query_id"]
        assert index == s["query_index"] and qid == s["query_id"]
        start, end = group["start"], group["end"]
        r = slice(start, end)
        fold = -1 if s["cv_fold"] is None else int(s["cv_fold"])
        assert (s["split"]=="holdout") == (fold==-1)
        assert np.all(folds[r]==-2) and end-start==s["labeled_candidate_count"]
        folds[r] = fold
        if (fold == -1) != (partition=="historical"):
            continue
        rows = mapping[r]
        urls = [identities[i][1] for i in rows]
        assert all(identities[i][0]==qid for i in rows)
        np.testing.assert_array_equal(np.asarray(group["judged_local_indices"])+group["pool_start"],rows)
        assert np.unique(source[r]).size == len(rows)
        cases.append((qid, fold, r, urls, labels[r], source[r], group["pool_end"]-group["pool_start"]))
    assert len(cases)==(2550 if partition=="dev" else 638) and set(folds)==set(range(-1,5))
    scores = score_archive(lr_path, ROLES, folds, mapping)
    scores.update(score_archive(fine_path, ["gbdt"], folds, mapping))
    return cases, scores


def discounted(grades, urls, order):
    seen = set()
    terms = []
    for i in order:
        terms.append(0. if urls[i] in seen else GAINS[grades[i]])
        seen.add(urls[i])
    return float(np.asarray(terms) @ DISCOUNTS[:len(terms)])


def ideal(unique_grades, capacity):
    gains = np.sort(GAINS[list(unique_grades.values())])[::-1][:capacity]
    return float(gains @ DISCOUNTS[:len(gains)])


def measure(cases, scores):
    details = []
    for qid, fold, rows, urls, labels, source, n_pool in cases:
        unique = dict(zip(urls, labels, strict=True))
        assert all(unique[url] == grade for url, grade in zip(urls,labels,strict=True))
        high_count = sum(grade>=3 for grade in unique.values())
        n = len(labels)
        assert 1<=n<=10
        idcg = ideal(unique,10)
        assert idcg>0
        fine = scores["gbdt"][rows]
        fine_order = np.lexsort((source,-fine))
        source_order = np.argsort(source)
        direct = discounted(labels, urls, fine_order)/idcg
        lr_orders = {role:np.lexsort((source,-scores[role][rows])) for role in ROLES}
        for k in BUDGETS:
            capped = discounted(labels,urls,fine_order[:k])/idcg
            cap_ceiling = ideal(unique,k)/idcg
            prefix = source_order[:k]
            prefix = prefix[np.lexsort((source[prefix],-fine[prefix]))]
            source_control = discounted(labels,urls,prefix)/idcg
            for role in ROLES:
                keep = lr_orders[role][:k]
                order = keep[np.lexsort((source[keep],-fine[keep]))]
                selected = {urls[i]:labels[i] for i in keep}
                observed = discounted(labels,urls,order)/idcg
                ceiling = ideal(selected,k)/idcg
                capacity_loss, selection_loss, ranking_loss = 1-cap_ceiling, cap_ceiling-ceiling, ceiling-observed
                if min(capacity_loss,selection_loss,ranking_loss) < -1e-12:
                    raise ValueError(f"Impossible ranking decomposition at {qid}/{role}/{k}")
                assert abs(1-observed-capacity_loss-selection_loss-ranking_loss)<1e-12
                if n<=k:
                    np.testing.assert_array_equal(order,fine_order)
                    assert abs(selection_loss)<1e-12 and abs(capacity_loss)<1e-12
                details.append(dict(query_id=qid,fold=fold,K=k,role=role,n_saved=n_pool,n_judged=n,
                    gbdt_rows=len(keep),shortlist_binds=int(n>k),ndcg=observed,capacity_loss=max(0,capacity_loss),
                    selection_loss=max(0,selection_loss),ranking_loss=max(0,ranking_loss),
                    shortlist_ceiling=ceiling,ideal_at_k=cap_ceiling,full_gbdt=direct,gbdt_at_k=capped,
                    source_then_gbdt=source_control,lr_only=discounted(labels,urls,keep)/idcg,
                    recall_ge3=sum(grade>=3 for grade in selected.values())/high_count if high_count else None))
    return details


def aggregates(details):
    group = defaultdict(list)
    for r in details:
        for subset in ("all",f"fold_{r['fold']}","fully_judged","actually_pruned"):
            if subset=="fully_judged" and r["n_saved"]!=r["n_judged"]: continue
            if subset=="actually_pruned" and not r["shortlist_binds"]: continue
            group[subset,r["K"],r["role"]].append(r)
    metrics=[]
    for (subset,k,role), rows in group.items():
        row = dict(subset=subset,K=k,role=role,queries=len(rows))
        for field in FIELDS:
            vals = [r[field] for r in rows if r[field] is not None]
            row[field] = float(np.mean(vals)) if vals else None
        assert abs(1-sum(row[f] for f in ("ndcg","capacity_loss","selection_loss","ranking_loss")))<1e-12
        metrics.append(row)
    return metrics,group


def bootstrap(deltas):
    n, cols = deltas.shape
    rng = np.random.default_rng(20261203)
    results=np.empty((10000,cols))
    for start in range(0,10000,100):
        index=rng.integers(0,n,(100,n))
        counts=np.bincount((index+n*np.arange(100)[:,None]).ravel(),minlength=n*100).reshape(100,n)
        results[start:start+100] = counts@deltas/n
    return np.quantile(results,(.025,.975),axis=0)


def contrasts(group):
    columns, keys = [],[]
    def add(k, role, reference, delta):
        keys.append(dict(K=k,role=role,reference=reference))
        columns.append(delta)
    for k in BUDGETS:
        items={}
        qids=None
        for role in ROLES:
            rows=group["all",k,role]
            ids=[r["query_id"] for r in rows]
            assert qids is None or ids==qids
            qids=ids
            items[role]=np.array([r["ndcg"] for r in rows])
            for ref in ("full_gbdt","gbdt_at_k","source_then_gbdt","lr_only"):
                add(k,role,ref,items[role]-[r[ref] for r in rows])
            add(k,role,"ranking_loss_minus_selection_loss",np.array([r["ranking_loss"]-r["selection_loss"] for r in rows]))
        for a,b in combinations(ROLES,2):
            add(k,a,b,items[a]-items[b])
    d=np.column_stack(columns)
    lo,hi=bootstrap(d)
    return [dict(**key,queries=len(delta),delta=float(delta.mean()),ci95_low=float(low),ci95_high=float(high),
                 wins=int((delta>1e-12).sum()),losses=int((delta < -1e-12).sum()))
            for key,delta,low,high in zip(keys,d.T,lo,hi,strict=True)]


def run(args):
    dev_lock=args.lock
    sources = {"lr_sha256":digest(args.lr),"gbdt_sha256":digest(args.gbdt),"protocol_sha256":digest(PROTOCOL),
               "split_sha256":digest(SPLIT_FILE)}
    if args.split=="historical":
        if dev_lock is None: raise ValueError("Historical evaluation requires a completed development lock")
        lock=json.loads(dev_lock.read_bytes())
        if lock["sources"]!=sources: raise ValueError("Inputs changed after development selection")
    cases,scores=inputs(args.split,args.lr,args.gbdt)
    details=measure(cases,scores)
    metrics,group=aggregates(details)
    comparisons=contrasts(group)
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/"per-query.csv",details)
    write_csv(out/"metrics.csv",metrics)
    write_csv(out/"contrasts.csv",comparisons)
    by_k = {}
    for k in BUDGETS:
        rows=[r for r in metrics if r["subset"]=="all" and r["K"]==k]
        high=max(r["ndcg"] for r in rows)
        if args.split=="dev":
            by_k[k]=dict(leading=[r["role"] for r in rows if high-r["ndcg"]<1e-12],best_oof=high,
                         scoring_rows_per_query=rows[0]["gbdt_rows"],pruned_queries=sum(r["shortlist_binds"] for r in group["all",k,ROLES[0]]))
    if args.split=="dev":
        active=[k for k in BUDGETS if by_k[k]["pruned_queries"]]
        save_json(out/"development-lock.json",dict(sources=sources,per_budget=by_k,
                  highest_quality_pruning_budget=max(active,key=lambda k:by_k[k]["best_oof"]),
                  overall_highest_quality_budget=max(BUDGETS,key=lambda k:by_k[k]["best_oof"]),
                  training_and_decision="Previously frozen five LR recipes. Select at each K from OOF development output before historical confirmation."))
    save_json(out/"audit.json",dict(split=args.split,queries=len(cases),judged_rows=sum(len(c[4]) for c in cases),
              saved_candidates=sum(c[-1] for c in cases),complete_judgment_pools=sum(len(c[4])==c[-1] for c in cases),
              repeated_judged_url_queries=sum(len(c[3])!=len(set(c[3])) for c in cases),
              folds=dict(Counter(c[1] for c in cases)),query_rows=len(details),sources=sources,
              development_lock_sha256=digest(dev_lock) if dev_lock else None))
    print(args.split,len(cases),"queries;",len(comparisons),"paired contrasts. Output",out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lr",type=Path,required=True)
    p.add_argument("--gbdt",type=Path,required=True)
    p.add_argument("--split",choices=("dev","historical"),required=True)
    p.add_argument("--lock",type=Path)
    p.add_argument("--output",type=Path,required=True)
    with threadpool_limits(limits=1):
        run(p.parse_args())
