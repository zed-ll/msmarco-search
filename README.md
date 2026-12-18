# MS MARCO 检索：BM25 + 自训双塔 Dense + RRF 混合

> 在 MS MARCO Passage Ranking v1 的 8,841,823 个真实网页段落上实现
> BM25、自训双塔 Dense Retrieval、FAISS 检索和 RRF 融合，并在 TREC DL 2020
> 留出主题上做一次冻结评测。

## 服务器实测结果（2026-12-16）

环境：RTX 4080 SUPER 32GB / PyTorch 2.8 / 官方 MS MARCO 全量
8,841,823 passages。评测协议：TREC DL 2020，54 个主题，冻结 manifest 后单次运行；
该测试集结果已被查看，后续复评均只能作为 post-hoc 实验。
Recall / MRR 使用 `rel >= 2` 二值相关性；nDCG 使用 0–3 分级标签，并按
trec_eval `ndcg_cut` 的线性 gain 计算。

| 检索阶段 | MRR@10 | nDCG@10 | Recall@100 | Recall@1000 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.6533 | 0.4796 | 0.5599 | 0.7863 |
| 自训双塔 Dense | 0.5939 | 0.4032 | 0.4095 | 0.6144 |
| **RRF(k=60) 混合（最终系统）** | **0.7647** | **0.5813** | **0.6567** | **0.8416** |

- RRF 相对单 BM25：MRR@10 **+17.1%**，nDCG@10 **+21.2%**。
- Dense 单模型弱于 BM25，贡献体现在与 BM25 的 RRF 融合中。
- dev.small（开发验证）：BM25 MRR@10 0.1840 / Recall@1000 0.8526；Dense
  MRR@10 0.1547 / Recall@1000 0.7991；RRF MRR@10 0.2683 / Recall@1000 0.9427。
- 聚合结果、最终三个阶段的 TREC run 和 qrels 保存在
  [`docs/results/search/`](docs/results/search/)；原始数据、模型权重和大型索引
  不入库。

![TREC DL 2020 三阶段检索指标](docs/figures/search_trec2020_metrics.png)

图：TREC DL 2020 冻结评测的三阶段指标（54 topics，nDCG@10 使用 trec_eval 线性 gain）。

## 目标与边界

```text
BM25 Top-K ───────┐
                  ├─ RRF 融合 ──→ Top-K
Dense Top-K ──────┘
```

- **训练**：官方 MS MARCO train qrels + BM25 hard negatives；
- **开发验证**：官方 dev.small，用于检查召回和生成开发阶段指标；
- **最终冻结测试**：TREC DL 2020，只在模型、FAISS、BM25 索引、RRF 参数全部冻结后运行；
- 所有训练和测试数据来自官方 MS MARCO / NIST 发布文件，不使用公开的 MS MARCO
  微调 checkpoint 冒充自训结果。

## 目录

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── docs/
│   ├── results/search/        # 服务器 run、qrels、指标和审计
│   └── figures/               # 结果图
├── configs/
│   ├── data.yaml
│   ├── dual_encoder.yaml
│   └── faiss.yaml
├── scripts/
│   ├── 00_preflight.sh
│   ├── 01_download_data.sh
│   ├── 02_audit_data.sh
│   ├── 03_build_bm25.sh
│   ├── 04_run_smoke.sh
│   ├── 05_train_dual_encoder.sh
│   ├── 06_build_dense_index.sh
│   ├── 07_evaluate_trec_frozen.sh
│   └── 08_audit_triples_coverage.py
├── src/search_project/
├── tests/
└── data/ artifacts/            # 运行时生成，已忽略
```

## 服务器前置条件

推荐 Linux、Python 3.10+（服务器使用 Python 3.12）、PyTorch 2.6–2.8。
Pyserini/Lucene 需要 JDK 21。服务器环境使用 `transformers 4.57.6`；
`requirements.txt` 已限制 `transformers < 5`，避免 5.x 的 kernels 集成在无
Hugging Face 直连环境下崩溃。`00_preflight.sh` 会检查 Java、faiss 和 pyserini。

```bash
# 在仓库根目录执行
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
```

建议至少 32GB GPU 显存、约 300GB 数据盘；训练默认每 1000 个 optimizer step
保存一次 step checkpoint，完成后可清理旧 step checkpoint，只保留 final / epoch 产物。
数据、Hugging Face 缓存和 artifacts 建议放到数据盘：

```bash
export HF_HOME=/autodl-tmp/hf-cache
export TRANSFORMERS_CACHE=$HF_HOME
```

## 执行顺序

### 阶段 0：下载、审计、smoke

```bash
bash scripts/00_preflight.sh
bash scripts/01_download_data.sh
bash scripts/02_audit_data.sh
pytest -q
bash scripts/04_run_smoke.sh
```

审计通过条件：collection、query、qrels 均存在且非空；qrels 4 列可解析；
qid/pid 可对齐；train/dev qid 不重叠。`configs/data.yaml` 已填入服务器实测的
文件 SHA256，下载阶段会强制校验。`04_run_smoke.sh` 只用官方数据的固定
小切片验证 I/O 和评测链路，其指标不可作为最终结果。

### 阶段 1：BM25

```bash
bash scripts/03_build_bm25.sh
```

生成 dev BM25 run、dev 指标和 train BM25 run。BM25 同时作为 Dense 的 hard-negative
来源。train qrels 中的 9 个特殊查询（如 `gülcan önel`、`define:semordnilap`）
在 Lucene 中零命中，因此没有 triples；覆盖审计由
`scripts/08_audit_triples_coverage.py` 记录，不静默填充。

### 阶段 2：Dense、FAISS、RRF

```bash
bash scripts/05_train_dual_encoder.sh
bash scripts/06_build_dense_index.sh
```

`05_*.sh` 从 BM25 run 构建 triples，流式训练共享权重双塔（当前每 query 使用 1 个
hard negative）；`06_*.sh` 分片编码
全量 collection 并构建 FAISS FlatIP 索引，同时生成 Dense/RRF 的 dev run 与
`artifacts/reports/dev_all_runs_metrics.json`。随后可以运行：

```bash
python scripts/08_audit_triples_coverage.py
```

该脚本检查 train qrels 中哪些 query 没有生成 triples，并输出覆盖审计。

### 阶段 3：冻结与最终评测

只有在 dev 上确定全部参数后才创建冻结清单：

```bash
python -m search_project.freeze create \
  --output artifacts/frozen_manifest.json \
  --input configs/data.yaml configs/dual_encoder.yaml configs/faiss.yaml \
          requirements.txt src scripts \
          artifacts/checkpoints/dual_encoder/final artifacts/faiss artifacts/bm25_index \
          data/raw/queries.trec-dl-2020.tsv \
  --parameter trec_hits=1000 \
  --parameter rrf_k=60 \
  --parameter binary_threshold=2

bash scripts/07_evaluate_trec_frozen.sh
```

- 冻结清单记录文件 SHA256、运行参数、Python/依赖版本和 Git 状态，并拒绝覆盖已有清单；
- 评测脚本先 verify manifest，再生成 BM25 / Dense / RRF run，最后才读取 qrels；
- 三个阶段分别评测并合并到
  `artifacts/reports/trec2020_all_runs_metrics.json`；
- 若冻结输入发生任何变化，评测脚本会拒绝运行。

## 核心产物

- `artifacts/frozen_manifest.json`：文件哈希、参数、环境；
- `artifacts/reports/dev_all_runs_metrics.json`：dev 阶段各检索指标；
- `artifacts/reports/trec2020_all_runs_metrics.json`：最终 BM25 / Dense / RRF 三阶段指标；
- `artifacts/runs/{bm25,dense,rrf}_trec2020.trec`：最终 run 文件；
- `artifacts/audits/msmarco_audit.json`：数据审计；
- `artifacts/reports/triples_coverage_audit.json`：训练 qid 覆盖审计。

## 已知限制

- Dense 单独检索弱于 BM25，RRF 的收益来自融合，不能写成“Dense 优于 BM25”；
- BM25 对 9 个特殊训练查询零命中，triples 覆盖不是 100%；
- TREC DL 2020 在本实验流程中已经被查看，后续改动不能称为新的盲测，只能标注为
  post-hoc 实验；
- 评测数据仍限定在 MS MARCO / TREC 的英文 passage 检索，不覆盖线上业务指标。

## 后续工作（未纳入当前结果）

- **Cross-Encoder 精排**：此前做过探索，但没有达到可用效果，因此没有纳入当前最终
  系统。后续若重做，需要增加候选负例、改用 pairwise/listwise loss、用 dev 做 early
  stopping，并在全新的未见测试集上评估；不能把当前 TREC 结果再当成新的盲测。
- **更强的 Dense 训练**：当前每个 query 只消费 1 个 BM25 hard negative，且每个
  query 只使用一个正例。后续可以尝试多负例、多正例 InfoNCE、更大的 batch 和
  dev 上的早停。
- **学习型融合**：目前使用固定 RRF(k=60)，可以进一步验证加权 RRF 或学习型排序
  融合；任何调参仍只能使用 dev，不能回看 TREC 再做选择。

## License

本仓库代码使用 [MIT License](LICENSE)；MS MARCO / NIST 数据遵循各自原始许可。
