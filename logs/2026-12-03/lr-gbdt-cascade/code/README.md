# 复现五种 LR 接 X74 GBDT

所有公开结果由同一组开发五折和固定历史划分产生。六张 CSV 可直接读取。使用冻结的 Rerank 工作区及其 Python 环境，可以从训练开始重建结果。工作区提供原始标签与候选、上游特征、折内掩码、X74 训练模块、完整池敏感性模块和对应运行库。

从本 `code/` 目录运行，第二个参数应指向尚未创建的目录。

```bash
bash reproduce.sh /path/to/Rerank ./independent-run
```

[reproduce.sh](reproduce.sh) 依次重训五个 LR 和共享的折内 GBDT，先计算开发分数、冻结每个 K 的选择，再进行历史复验。随后独立核对逐 query 误差分解，并补算原始池中未判结果参与截断的情况。脚本结尾用 `cmp` 将新生成的六份公开 CSV 与本仓库文件逐字节比较。[同批模型的 LR 重训代码](../../../2026-12-02/coarse-lr/code/training_experiments.py)

- [evaluate.py](evaluate.py) 对全池 GBDT、全池打分只输出 K、源顺序前 K 再重排、LR 原序及级联计算指标。按冻结的原始位置破同分。三项损失共用全池已判候选的理想 DCG。配对区间按 query 重抽 10,000 次。
- [diagnose.py](diagnose.py) 独立计算各等级 URL 的遗漏、入围后的逆序和每个 query 的损失。案例中 H1、H2 和候选代号仅用于组内核查。
- [publish_tables.py](publish_tables.py) 从完整复验输出提取公开汇总。若已有训练及评估归档，可以单独运行 `python3 publish_tables.py RUN_DIRECTORY NEW_OUTPUT_DIRECTORY`。
- `controls.csv` 的 `delta` 是级联减去指定对照。 `lr_only` 指同一个 LR 短名单保持 LR 原序，`source_then_gbdt` 指按候选原始位置截断后接同一个 GBDT，`gbdt_at_k` 指全池 GBDT 后只返回 K 条，`full_gbdt` 指全池 GBDT 返回全部已判候选。`loss-breakdown.csv` 的区间对应名单内排序损失减去 LR 漏筛损失。`high-grade-errors.csv` 的 `ge3` 对 3、4 级并集计算容量。两个单独等级各自的容量可能竞争同一个位置。[评估协议](protocol.json) · [发布结果](../results/)
