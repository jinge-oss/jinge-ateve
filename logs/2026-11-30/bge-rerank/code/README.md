# 原实验代码

这里保留了 Python 原脚本及它们在 Rerank 工作区的相对目录。`experiments/` 下的源码可放回对应路径。完整回放需要原工作区内的冻结候选池、标签、特征提供器、统计文件，以及已训练的 74/75 维 LightGBM 模型。

| 入口 | 用途 |
|---|---|
| [score_encoder.py](experiments/x74-ranking-diagnosis-20261130/cross-encoder/score_encoder.py) | 用冻结的官方 BGE 批量生成 query–chunk 的原始 logit。可通过 `--records` 传入包含 `query` 和 `chunk` 的 JSONL |
| [evaluate_encoder.py](experiments/x74-ranking-diagnosis-20261130/cross-encoder/evaluate_encoder.py) | 对照 74 维、BGE 原始分数和 75 维，记录 NDCG@10、配对区间及切片 |
| [bge_worker.py](experiments/top100-74-75-holdout638-20261130/bge_worker.py) | 本地进程内加载 BGE，逐请求打分并记录分词及推理耗时 |
| [run_replay.py](experiments/top100-74-75-holdout638-20261130/run_replay.py) | 运行四条排序路径，保存初排、最终 NDCG@10 和逐请求计时 |
| [combine_results.py](experiments/top100-74-75-holdout638-20261130/combine_results.py) | 核对两批数据和模型版本，再从逐 query 记录重算全集均值和分位数 |

## 原工作区里的回放入口

需要两个 Python 环境。排序环境含 LightGBM 和 NumPy，BGE 环境含 PyTorch、Transformers 和 NumPy。设置 `BGE_PYTHON` 为 BGE 环境的解释器路径，`BGE_CHECKPOINT` 为[固定版本的权重和分词文件](https://huggingface.co/BAAI/bge-reranker-v2-m3/tree/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e)所在目录。原试验中的 Apple Metal 使用 `--device mps`。

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ranking-model/.venv/bin/python -B \
  experiments/top100-74-75-holdout638-20261130/run_replay.py \
  --partition holdout \
  --checkpoint "$BGE_CHECKPOINT" \
  --bge-python "$BGE_PYTHON" \
  --output experiments/top100-74-75-holdout638-20261130/replay-holdout
```

使用 `--partition train` 回放开发集训练数据。脚本生成四组分数表、机器可读汇总及完整的逐 query 计时。
