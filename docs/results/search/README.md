# MS MARCO / TREC DL 2020 结果证据

## 文件

- `runs/{bm25,dense,rrf}_trec2020.trec.gz`：最终阶段 run（gzip 压缩）；
- `qrels.trec-dl-2020.tsv`：NIST 官方 TREC DL 2020 passage qrels
  （来源：<https://trec.nist.gov/data/deep/2020qrels-pass.txt>）；
- `metrics/`：按当前 `evaluate.py`（trec_eval 线性 gain）重新计算的逐阶段指标；
- `audits/msmarco_audit.json`：服务器原始审计（绝对路径已清理为相对路径）；
- `audits/triples_coverage_audit.json`：train qrels 与 triples 的覆盖差异。

## 复核方式

```bash
export PYTHONPATH="$PWD/src"
gzip -dc docs/results/search/runs/bm25_trec2020.trec.gz > /tmp/bm25.trec
python -m search_project.evaluate \
  --qrels docs/results/search/qrels.trec-dl-2020.tsv \
  --run /tmp/bm25.trec \
  --threshold 2 \
  --cutoffs 10 100 1000 \
  --output /tmp/bm25_metrics.json
```

Dense 和 RRF 同理。`metrics/trec2020_all_runs_metrics.json` 保存了三个阶段合并后的结果。
当前口径为：Recall/MRR 使用 `rel >= 2` 二值相关性，nDCG 使用 0–3 分级标签和线性 gain。

## 结果摘要

| 检索阶段 | MRR@10 | nDCG@10 | Recall@1000 |
| --- | ---: | ---: | ---: |
| BM25 | 0.6533 | 0.4796 | 0.7863 |
| Dense | 0.5939 | 0.4032 | 0.6144 |
| RRF | 0.7647 | 0.5813 | 0.8416 |
