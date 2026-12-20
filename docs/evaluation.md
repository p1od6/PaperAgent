# 评测指南

## 1. 检查环境和问答流程

在项目根目录激活虚拟环境，然后运行：

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

只检查网页相关功能：`python -m pytest tests/test_web.py -q`。这组测试使用离线模型响应，覆盖会话恢复、原文导入、索引切换、引用渲染和请求校验，不调用付费 API。后端使用 [FastAPI](https://fastapi.tiangolo.com/)，复用 `ResearchPipeline`；新增前端时也可以直接调用 `/api/` 下的接口，接口定义见 `/openapi.json`。写入请求需要 `X-PaperAgent: workspace` 请求头。

检查多轮证据追问：

```bash
python -m pytest tests/test_conversation_evidence.py -q
python -m eval.run_conversation_checks --dry-run
python -m eval.run_conversation_checks --model deepseek-flash
```

第一条使用离线合成场景。最后一条使用两篇虚构论文、合成历史、真实检索模型和 API，检查引用追问、跨话题追问、错误旧结论纠正和证据不足。它不会读取你的会话或论文库，会消耗 API 额度；失败时返回非零退出码，详细记录保存在 `eval/results/conversation-checks/`。可用 `--case partial` 只重跑一个场景。

以下评测使用项目提供的示例论文。先按 [README](../README.md) 中的“示例论文与终端”准备模型和索引，再校验数据：

```bash
python -m eval.validate_datasets
python -m eval.long_memory_data --validate-only
```

运行完整问答评测：

```bash
python -m eval.run_rebuild --suite all --device cpu --output-dir eval/results/my-run
```

只测意图分类、Query 改写和边界判断：

```bash
python -m eval.run_rebuild --suite components --workers 3 --device cpu --output-dir eval/results/my-components
```

## 2. 检索与重排序

按顺序运行以下三组命令，后一步读取前一步的结果。先对比 BM25 使用原查询和英文查询的效果：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python -m eval.compare_sparse_queries --output-dir eval/results/my-sparse-query-run --device cpu
```

使用记录中的同一批中英文查询，评估在语义检索上加入关键词检索的效果：

```bash
python -m eval.compare_hybrid_fusion --source eval/results/my-sparse-query-run --output-dir eval/results/my-fusion-run --device cpu
```

这条命令不调用大模型 API。脚本按论文划分调参和验证问题，保存参数选择记录，并加入 40 候选的纯稠密对照。结果中的 `development` 和 `validation` 分别对应参与、未参与本轮参数选择的问题。

重排序补测允许同一问题有多个正确段落。第一条命令用 DeepSeek 给候选段落分级，按批保存，重复运行可以接着上次进度继续。`--budget-yuan` 限制此目录内有费用记录的累计调用，按高峰且缓存未命中的价格估算。后两条命令在本地计算模型分数和指标。

```bash
python -m eval.compare_reranking label --source eval/results/my-fusion-run --output-dir eval/results/my-rerank-run --budget-yuan 20
python -m eval.compare_reranking score --source eval/results/my-fusion-run --output-dir eval/results/my-rerank-run
python -m eval.compare_reranking report --source eval/results/my-fusion-run --output-dir eval/results/my-rerank-run
```

## 3. 长对话记忆

先检查计划，再跑一组对话：

```bash
python -m eval.run_long_memory --dry-run
python -m eval.run_long_memory --suite replay --model deepseek-flash --conversation-limit 1 --output-dir eval/results/long-memory-pilot
```

运行全部对话时去掉 `--conversation-limit 1`；测试完整问答流程时将 `--suite replay` 改为 `--suite e2e`。记忆分组和结果文件的读法见[记忆设计与评测](memory.md)。

## 4. 平均 Token 开销

比较基线和当前代码：

```bash
python -m eval.run_token_efficiency prepare --suite full --baseline-ref 00c7a60 --model deepseek-flash --output-dir eval/results/token-comparison
python -m eval.run_token_efficiency run --workers 3 --output-dir eval/results/token-comparison
python -m eval.run_token_efficiency judge --judge-model deepseek-v4-pro --workers 3 --output-dir eval/results/token-comparison
python -m eval.run_token_efficiency summarize --output-dir eval/results/token-comparison
```

`--baseline-ref` 指定修改前的 Git 提交；上面的提交是本次 Token 优化的基线。`prepare` 保存旧代码、当前代码和相同的测试输入；`run` 分别运行两版；`judge` 使用独立模型对照参考答案评分；`summarize` 生成 `summary.json`。评分模型可通过 `--judge-model` 更换。

`full` 测试集包含 120 轮主对话、96 轮长对话、3 轮概念问答和 1 轮文献筛选，共 220 轮；两版合计执行 440 轮问答。原有的 70 轮端到端集选自主对话集，报告中单列结果，不重复计数。先检查能否跑通时，将 `--suite full` 改成 `--suite pilot`，只运行 24 轮。

两版使用相同的论文片段，测试的是问答链路的 API 开销。每轮用量包含所有阶段的输入、输出、格式修复、证据复核和记忆压缩；平均值按全部用例计算，失败的回答也计入。评分模型的用量另列。报告按主对话、长对话、辅助用例分别列出 Token 和质量结果，并列出哪些题目变好或变差。`--workers 3` 同时处理三组独立对话，同一对话内仍按顺序提问。

运行中断后可以使用同一命令继续；余额不足等 API 中断前的用量会单列保留。更换代码或数据后请用新目录。用量以 API 返回值为准，缺失时停止计数，不按零计算。这里比较 Token 数；费用还取决于输入、输出单价和缓存折扣。

数据校验、离线测试、本地检索评分和报告汇总均在本机完成。调用模型回答、标注或评分的步骤会消耗 API 额度。结果保存在各自的 `--output-dir` 中；中断后用相同命令继续，修改代码、数据或配置后使用新目录。

## 5. 如何解读本次结果

检索集共 100 题，按论文划分开发集和验证集，各含 10 篇论文、50 题。下表只列验证集。计算 Recall@5 时，每题用前五名里相关段落的数量除以该题整个标注候选池里的相关段落数量，再取平均。DeepSeek V4 Pro 标为“部分支持”或“直接回答”的段落都计入。

| 方法 | 段落 Recall@5 | nDCG@5 | 前五名命中原标注段落 |
| --- | ---: | ---: | ---: |
| 纯稠密召回 | 30.20% | 0.5656 | 56% |
| 混合召回 | 34.94% | 0.5815 | 60% |
| 纯稠密召回＋重排序 | 38.78% | 0.6916 | 76% |
| 混合召回＋重排序 | 39.98% | 0.6994 | 74% |

平均每题有 11.18 段标为相关。40/50 题有超过五段相关证据，因此即使从整个标注池里任选最好的五段，平均覆盖率上限也是 57.07%。限制到实际混合召回候选后，理想排序上限为 52.64%。从这个上限到实测值还差 12.66 个百分点。例如 LongBench 的记忆与上下文理解问题中，说明“去掉上下文，仅给问题，再比较得分”的段落，重排序模型单独打分列第 3，混合召回初排列第 30，等权合并后降至第 9。同期有一段只介绍测试文本长度分布，初排列第 1，合并后仍列第 2。按论文整组重采样（10,000 次，种子 42），39.98% 的描述性 95% 区间约为 33.8%～46.8%。

公开结果也受每题标注数量影响。E5-base-v2 在 SciFact（300 题、平均 1.1 篇相关文档）的 Recall@5 为 79.49%，在 NFCorpus（323 题、平均 38.2 篇）为 13.17%。两个公开任务按文档计数，本项目按论文内的段落计数。[E5 模型卡](https://huggingface.co/intfloat/e5-base-v2/blob/main/README.md?code=true) · [BEIR 数据集统计](https://github.com/beir-cellar/beir/wiki/Datasets-available)

问答用量对照覆盖 38 组对话、220 轮，两版使用相同证据。平均每轮输入和输出合计从 15,259 Token 降至 10,164 Token，通过质量与依据检查的轮次从 196 增至 203。在应当作答的 182 轮里，误拒从 10 轮增至 17 轮。
