# Natural Questions 单卡检索增强问答实验

在 RTX 4060 Laptop 8 GB 上，比较 RAG-Sequence、REPLUG-LSR 和 Adaptive-RAG 的核心机制。三组都实际更新参数。完整脚本和逐题结果保存在本仓库，预训练模型、语料与训练后的权重放在本机。

**[三页实验报告（PDF）](实验复现与对比分析.pdf) · [可编辑正文](实验复现与对比分析.md) · [结果表](results/summary.csv) · [配对区间](results/paired.json)**

V1 在 1,024 道留出题中答对 313 题，EM 30.57%，比闭卷多答对 288 题。第二轮检索纠正 25 题，同时改错 23 题。V3 比固定单步少检索 9.57%，分批执行后每题耗时增加了 58.4%。

![八组实验的 EM、F1 与批均摊耗时](figures/overview.png)

## 运行

本次环境为 WSL2、Python 3.14.4、PyTorch 2.14.1+cu130、Transformers 5.20.1，GPU 支持 BF16。以下命令在仓库根目录执行。`TORCH_DISABLE_NATIVE_JIT=1` 让本机在缺少 Python 开发头文件时也能用 CUDA 执行解码。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export TORCH_DISABLE_NATIVE_JIT=1
python -m unittest -v
python download.py
python prepare.py
python train.py
python evaluate.py
python router_check.py
python analyze.py
python figures.py
```

已有结果可直接运行 `python analyze.py` 在 CPU 上复算 EM、F1 和配对区间。检索命中由评测时的段落文本计算。完整重跑会覆盖 `results/` 和 `checkpoints/` 中的同名文件，建议在新克隆中运行。硬件、并行计算和软件版本可引起小幅数值差异。

## 实验顺序

1. `download.py` 用固定提交下载 [NQ-DPR](https://huggingface.co/datasets/xfact/nq-dpr/tree/a93120d35a01e67b15bef4a0e3bb7963826f3015)、[DPR 文档塔](https://huggingface.co/facebook/dpr-ctx_encoder-single-nq-base)、[查询塔](https://huggingface.co/facebook/dpr-question_encoder-single-nq-base) 和 [FLAN-T5-small](https://huggingface.co/google/flan-t5-small)，逐文件校验 SHA-256。数据镜像为 HF Mirror，模型镜像为 ModelScope。
2. `prepare.py` 从所发布的 `dev.json` 重划互斥子集，保存题号、问题与参考答案。按原始排名逐层汇集所有问题的段落，到第 15 层时超过 10 万条。按原始 ID 去重，标题和正文作为 DPR 输入，截到 192 tokens。`data/passages.json` 的零基数组下标即逐题记录的 `ids`，可映射回原始 ID。检索时对整个 `105520 × 768` 矩阵做内积搜索。该题目相关的候选池包含留出题的检索结果，库的构成有利于相关段落覆盖，不能外推为全维基库上的性能。
3. `train.py` 依次训练闭卷、RAG-Sequence 和 REPLUG-LSR。两个生成器独立从 FLAN-T5-small 初始化。两个可训练查询塔独立从同一个 DPR 检查点初始化，文档塔固定。V2 冻结 V1 的生成器，训练时可以用参考答案获取其条件概率。可分别执行 `python train.py closed`、`python train.py rag`、`python train.py lsr`。最后一项需要 `checkpoints/rag_lm`。
4. `evaluate.py` 使用 `router_train` 的三路实测 F1 构造标签，冻结问答系统，训练问题分类器。按权重分组先验证后测试。`inference.py` 实现解码和评分，`bm25.py` 实现词项对照。`test_methods.py` 包含可在 CPU 运行的单元测试。
5. `analyze.py` 逐题核验 ID 和得分，汇总验证集与测试集，计算 10,000 次配对 bootstrap 的百分位区间。种子 42，重采样单位为题目，区间仅反映该样本上的抽样不确定性。
6. `router_check.py` 是事后补充对照，仅对验证题推理。先核验可从同一初始化复现原分类器，再固定训练标签、移除类别加权。验证集答对数从 50/256 升至 57/256，结果在 `results/dev_unweighted.json`。此对照独立于八组主实验。

## 报告与图表

`python figures.py` 从原始汇总表、配对区间和混淆矩阵重绘图，需安装 Noto Sans CJK SC 字体。正文包含针对本次运行的人工分析；如重跑后数值改变，需同步更新正文。使用以下命令从 Markdown 排版 PDF：

```bash
python -m pip install mistune==3.3.4 playwright==1.64.0
python -m playwright install chromium
python report.py
```

`results/sha256.txt` 保存本次原始数据、预训练权重、索引和训练产物的散列值。本机可用 `sha256sum -c results/sha256.txt` 查验留存文件。重新训练无需逐字节相同。

## 读懂记录

| 文件或方法 | 含义 |
|---|---|
| `results/corpus.json`、`splits.json`、`index.json`、`run.json` | 语料、题目划分、索引成本和实际环境 |
| `results/train_*.json` | 每步损失、可训练参数量、阶段耗时与峰值显存 |
| `results/router_labels.json` | 仅用于训练路由的题目、三路 F1 和标签 |
| `results/{dev,test}_*.json` | 每批用时、逐题预测、最终检索下标、EM、F1 和命中标志。两步检索另存初答和首次下标 |
| `results/summary.csv`、`paired.json`、`routing.json` | 汇总结果、配对差和路由混淆矩阵 |
| `closed` | 仅用问题训练和推理 |
| `bm25`、`frozen`、`rag` | 同一 V1 生成器和序列解码，分别用 BM25、初始 DPR、联合训练后的 DPR |
| `ensemble`、`lsr` | 同一 V1 生成器和逐词集成，分别用初始 DPR、LSR 训练后的 DPR |
| `two` | 固定执行两次 LSR 检索，第二次将初答加入检索词，再按原问题作答 |
| `adaptive` | 在线三路分流，分别执行 `closed`、`lsr`、`two`。含分类计算和子批开销 |

`Hit5` 衡量最后 5 段标题或正文中是否出现任一非空归一化答案，按词边界匹配。无检索题按未命中计，纯闭卷组留空。`lm_inputs` 统计每题送入生成器的输入序列数，文档并行处理。`ms` 是批量同步计时除以题数，覆盖问题编码、搜索、分词、生成与解码，排除模型加载、离线建库和评分。`peak_MiB` 取 PyTorch 最大已分配显存，含当时常驻模型和索引。训练时长排除加载和写盘。

## 方法来源

- Kwiatkowski 等，[Natural Questions](https://aclanthology.org/Q19-1026/)，TACL 2019。
- Karpukhin 等，[DPR](https://aclanthology.org/2020.emnlp-main.550/)，EMNLP 2020。
- Lewis 等，[RAG](https://arxiv.org/abs/2005.11401)，NeurIPS 2020。
- Shi 等，[REPLUG](https://aclanthology.org/2024.naacl-long.463/)，2023 预印本，NAACL 2024。
- Jeong 等，[Adaptive-RAG](https://aclanthology.org/2024.naacl-long.389/)，NAACL 2024。
- Chung 等，[Scaling Instruction-Finetuned Language Models](https://arxiv.org/abs/2210.11416)，FLAN-T5。
