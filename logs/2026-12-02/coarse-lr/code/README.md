# 复现独立 LR 实验

本目录发布了标题/正文差值消融和五个冻结 LR 的折外重训代码。原始候选、人工标签、X104 矩阵、逐折掩码的训练归档和既有实验模块由 Rerank 工作区提供。结果表与冻结清单可直接在 GitHub 查阅。

以下命令从本 `code/` 目录运行。将工作区路径替换为包含 `experiments/`、`ranking-model/` 和 `releases/` 的目录。为每次运行使用新的输出目录。

```bash
export RERANK_ROOT=/path/to/Rerank
PY="$RERANK_ROOT/ranking-model/.venv/bin/python"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export DYLD_LIBRARY_PATH="$RERANK_ROOT/experiments/feature-exploration-extension-20261105/runtime/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"

"$PY" -B feature_experiments.py --stage gaps --output ./gap-run
"$PY" -B feature_experiments.py --stage coefficient-sweep --output ./width-run
"$PY" -B training_experiments.py --output ./lr-run
python3 publish_tables.py "$RERANK_ROOT" ./published-tables
```

- [feature_experiments.py](feature_experiments.py) 在原五折内重训 87、正反向 90、三个单项消融，再按开发掉分选取做双向差值的通道。减列可选 `boundary-pruning`、`coefficient-sweep`、`single-ablation` 和 `group-ablation`，分别调用冻结工作区中对应的选列与训练实现。
- [training_experiments.py](training_experiments.py) 使用五套固定配方、各自的外折掩码与训练折内缺失处理。它核对每个 query 的独立 LR 分数，生成后续级联使用的已判行原始分数。
- [publish_tables.py](publish_tables.py) 只需 Python 标准库，从工作区归档重建四张 CSV 和五版本特征清单。`date` 是该组实验或冻结复验的日期。`split=oof` 和 `historical_test` 分别对应 2,550 和 638 个 query。有些开发方案未进入历史复验，只列有实测结果的行。明细的空列表示该来源未记录该字段。总表中的 `raw_inputs` 包括计算派生特征所需的 X104 操作数。[发布结果](../results/)
