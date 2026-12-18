# Natural Questions 单卡检索增强问答实验

在 RTX 4060 Laptop 8 GB 上，比较 RAG-Sequence、REPLUG-LSR 和 Adaptive-RAG 的核心机制。三组都实际更新参数。完整脚本和逐题结果保存在本仓库，预训练模型、语料与训练后的权重放在本机。

**[四页实验报告（PDF）](实验复现与对比分析.pdf) · [可编辑正文](实验复现与对比分析.md) · [首轮结果](results/summary.csv) · [第二轮结果](results/round2/summary.csv)**

## 三个原版的同题对比

首轮三版均使用同一组 1,024 道题。复核列来自另外 2,048 道题，保留原权重和种子 42。每轮内，V1 答对最多，V2 批均摊耗时最短，V3 检索次数最少。

| 版本 | 首轮答对 | 首轮 EM | 首轮 F1 | 首轮检索/题 | 首轮 ms/题 | 复核 EM |
|---|---:|---:|---:|---:|---:|---:|
| V1 RAG-Sequence（2020） | 313 | **30.57%** | **37.62%** | 1 | 18.35 | **29.59%** |
| V2 REPLUG-LSR（2023） | 286 | 27.93% | 36.27% | 1 | **15.86** | 28.86% |
| V3 Adaptive-RAG（2024） | 202 | 19.73% | 26.16% | **0.904** | 25.12 | 19.92% |

V1 相比闭卷多答对 288 题。固定生成器后，微调查询塔比初始 DPR 多答对 14 题，复核时多答对 20 题，两轮配对区间均包含零。V2 的训练损失下降，但相同解码方式下首轮比初始 DPR 少答对 14 题。V3 相对 V2 净少答对 84 题，其中 81 题来自闭卷分支。这两项发现分别引出了对检索监督和路由门槛的调整。

![八组实验的 EM、F1 与批均摊耗时](figures/overview.png)

## 第二轮：检索监督与路由门槛

用新划出的 768 道题选参，另外 2,048 道题独立复核。题号与首轮各组互斥，索引仍为首轮的题目相关候选池。两项改动分别测量：调整路由门槛时沿用原版 LSR。见[复核方案](results/round2/protocol.md)、[检索器选择](results/round2/lsr_selection.json)、[路由阈值网格](results/round2/router_selection.json)、[分种子结果](results/round2/seeds.json)和[配对区间](results/round2/paired.json)。

- **路由门槛**：闭卷 0.70、两步 0.95，其余走单步。与原路由相比，EM 从 19.92% 提高到 27.05%，多答对 146 题，批均摊耗时从 24.24 降至 16.83 ms/题。固定单步仍以 15.55 ms/题取得 28.86% EM。
- **LSR 教师分布**：把整句概率换成逐词概率的几何均值，三个种子分别多答对 7、9、15 题。平均 EM 从 28.78% 提高到 29.28%，差值的配对 95% 区间为 [−0.18, 1.20] 个百分点。当前样本仍不足以确认稳定收益。

![第二轮同题 EM 差（百分点）和 95% 配对区间](figures/confirmation.png)

在首轮 `evaluate.py` 完成并保存权重后，依次运行：

```bash
python refine.py lsr
python refine.py router
python refine.py repeat
python refine.py confirm
python analyze_refinement.py
```

- `lsr` 固定 V1 生成器，在同一训练集比较教师分布的温度、答案长度归一化和初始 DPR 先验。`router` 用原三路预测和分类概率离线选取门槛。两阶段只用校准题评分。
- `repeat` 分别用种子 43、44 训练原版和选出的 LSR 变体。种子 42 的原版来自首轮，变体来自 `lsr` 阶段。`confirm` 只读选定参数，在复核集实际推理。每种方法先用第一批校准题预热，再做 CUDA 同步计时。
- `analyze_refinement.py` 可直接在 CPU 上复算第二轮结果。`cal_*.json` 和 `confirm_*.json` 按划分保留逐题输出；`geo` 表示词概率几何均值，`gated` 表示增加置信度门槛。`paired.json` 名称中的 `_mean` 表示先在题内平均三个种子，再按题重采样。`routes.json` 逐分支统计相对原 V2 单步的得失。

## 环境与首轮运行

本次环境为 WSL2、Python 3.14.4、PyTorch 2.14.1+cu130、Transformers 5.20.1，GPU 支持 BF16。安装与 Python 版本匹配的开发头文件（含 `Python.h`）后，按 PyTorch 默认 JIT 设置运行。以下命令在仓库根目录执行。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python download.py
python prepare.py
python train.py
python evaluate.py
python router_check.py
python analyze.py
python figures.py
```

已有结果可直接运行 `python analyze.py` 在 CPU 上复算首轮 EM、F1 和配对区间。检索命中由评测时的段落文本计算。完整重跑会覆盖 `results/` 和 `checkpoints/` 中的同名文件，建议在新克隆中运行。硬件、并行计算和软件版本可引起小幅数值差异。

两轮主表的计时来自补装开发头文件前的同一环境，当时未启用 PyTorch 原生 JIT。补装后以默认 JIT 复核 768 道校准题，原版及几何均值版 LSR 的逐题记录、门槛路由的分支选择均与留存结果一致。主表保留同一环境下测得的时间。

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

`results/sha256.txt` 与 `results/round2/sha256.txt` 保存原始数据、预训练权重、索引和两轮训练产物的散列值。本机可用 `sha256sum -c results/sha256.txt results/round2/sha256.txt` 查验留存文件。重新训练无需逐字节相同。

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
