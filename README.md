# SimSTC-Fraud — 基于异构图神经网络的诈骗电话检测

本项目基于 SimSTC（**Sim**ple **S**hort **T**ext **C**lassification）框架，将其 SHINE 异构图神经网络应用于**中文电话对话的诈骗检测**任务。核心思路是将每条对话建模为异构图中的查询节点（Query），联合词性标签（Tag）、词语（Word）、命名实体（Entity）三类辅助节点，通过双层图卷积网络（GCN）与跨类型信息聚合学习对话的稠密向量表示，最终由 MLP 分类器给出"正常/诈骗"二分类判定。

相较于原始 SimSTC 框架（面向英文短文本分类，使用无监督对比学习 UCL），本项目的主要工作包括：

- **中文诈骗对话数据预处理流水线**：jieba 分词、粗粒度 POS 映射、正则实体提取、PMI/TF-IDF 图构建、BERT 实体编码。
- **纯监督训练器**：去除 UCL 对比学习损失，加入早停策略（Early Stopping），基于外部 CSV 提供的 train/test 划分进行训练。
- **模型持久化与推理**：checkpoint 保存/加载，支持对图中已有节点和测试集进行推理评估。
- **鲁棒性评估体系**：基于 LLM 的语义扰动生成（C/U/E 三策略）、冻结模型扰动推理，输出性能衰减率（PD）与标签翻转率（LFR）等多维度鲁棒性指标。
- **结果可视化**：性能对比柱状图、混淆矩阵热力图等。

> 仓库中保留了原始 SimSTC 框架的英文数据集处理代码（`preprocessing/preprocess.py`、`trainers/trainer.py`、`original_datasets/` 等），这些文件来自参考文献，本项目实际实验未使用，仅供参考。

## 项目结构

```
SimSTC-main/
├── models/                     # 模型核心模块
│   ├── model.py                #   SHINE 异构图神经网络
│   ├── gcn.py                  #   图卷积层（支持 identity 模式）
│   └── cl.py                   #   MLP 分类器 + 无监督对比学习 (UCL，本实验未使用)
│
├── trainers/                   # 训练逻辑
│   ├── trainer_fraud.py        #   诈骗检测训练器（纯 CE 损失，早停，外部数据划分）
│   └── trainer.py              #   原始训练器（CE + UCL，面向英文数据集，本实验未使用）
│
├── preprocessing/              # 数据预处理流水线
│   └── preprocess_fraud.py     #   中文诈骗对话预处理（jieba + BERT）
│
├── evaluation/                 # 推理与评估
│   ├── inference.py            #   模型推理（对图中已有节点）
│   ├── evaluate_robustness.py  #   鲁棒性评估（冻结模型 + 扰动邻接矩阵推理）
│   └── perturb_test.py         #   语义扰动生成（基于 Ollama LLM）
│
├── tools/                      # 工具脚本
│   ├── check_labels.py         #   标签分布检查
│   ├── plot_results.py         #   鲁棒性实验结果可视化
│   └── res_table.py            #   多模型性能对比柱状图
│
├── util/                       # 通用工具
│   └── utils.py                #   稀疏/稠密张量转换、跨类型聚合、随机种子等
│
├── data/                       # 数据
│   ├── fraud_data/             #   预处理后的诈骗检测图数据
│   ├── 训练集结果.csv           #   原始训练集 CSV
│   └── 测试集结果.csv           #   原始测试集 CSV
│
├── bert-base-chinese/          # 预训练中文 BERT 模型
├── fraud/                      # 诈骗模型 checkpoint 产物
│
├── requirements.txt            # Python 依赖
└── ...
```

## 实验流程

整套实验按以下顺序执行，每一步均可独立运行，步骤间通过文件系统传递中间产物。

### 依赖环境

核心依赖如下，完整列表见 `requirements.txt`：

- Python 3.12+
- PyTorch 2.x（稀疏张量支持）
- Transformers（BERT 模型加载）
- scikit-learn（TF-IDF、评估指标）
- jieba（中文分词）
- NumPy / SciPy / Pandas
- Matplotlib / Seaborn（可视化）
- tqdm（可视化进度条）

快速安装：

```bash
pip install -r requirements.txt
```

> 模型 **bert-base-chinese** 需从手动从 **Hugging Face** 下载。（https://huggingface.co/google-bert/bert-base-chinese/tree/main）

### 第一步：数据预处理

将 `data/训练集结果.csv` 和 `data/测试集结果.csv` 转换为异构图结构数据，这是所有后续步骤的基础。

```bash
python preprocessing/preprocess_fraud.py
```

- 输入 CSV 需包含 `specific_dialogue_content`（对话文本）和 `is_fraud`（0/1 标签）字段
- 使用 jieba 分词、粗粒度 POS 映射（将 100+ 种细粒度标签合并为约 20 个大类）、正则实体提取（手机号、固话、金额、银行卡号、身份证号共 5 类）
- 词向量默认随机初始化（300 维），可在 `preprocessing/preprocess_fraud.py` 顶部配置 `WORD_EMB_PATH` 指向腾讯中文词向量文件
- 调用 `bert-base-chinese` 以 [CLS] 向量编码实体（768 维）
- 输出至 `data/fraud_data/`，包括：TF-IDF 加权 Query 关联矩阵、PMI 共现矩阵、词向量、BERT 实体嵌入、标签与索引文件、词汇表信息

预处理核心步骤：读取 CSV → 解析 left/right 对话格式 → 分词/POS/实体提取 → 构建词汇表（过滤频次 < 5）→ 计算 PMI 共现矩阵（窗口 k=5，仅保留正值）→ 计算 TF-IDF 跨类型关联矩阵 → 加载词向量 → BERT 编码实体 → 序列化保存。

### 第二步：模型训练

加载预处理生成的图数据，构建 SHINE 模型并执行纯监督训练。

```bash
python trainers/trainer_fraud.py
```

参数在 `trainers/trainer_fraud.py` 顶部集中配置：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `SEED` | 42 | 随机种子 |
| `HIDDEN_SIZE` | 256 | GCN 隐藏层维度 |
| `LR` | 1e-3 | Adam 学习率 |
| `WEIGHT_DECAY` | 5e-5 | 权重衰减 |
| `DROP_OUT` | 0.5 | Dropout 比率 |
| `MAX_EPOCH` | 100 | 最大训练轮数 |
| `EARLY_STOP_PATIENCE` | 10 | 早停耐心轮数（验证集无提升即停止） |
| `NODE_DROP_PROB` | 0.2 | 词节点随机丢弃比例（仅训练时，不影响 GCN 计算） |
| `LABEL_SMOOTHING` | 0.1 | 标签平滑系数（防止过置信） |

训练过程：每 epoch 先对词节点做随机屏蔽（Node Dropout）→ GCN 前向（含邻接归一化）→ 温度 Softmax 跨类型聚合 → 类型注意力加权拼接 → MLP 分类 → Label Smoothing 交叉熵损失 → 反向传播。每 5 个 epoch 用完整图评估一次，验证集最优时保存 checkpoint 至 `fraud/checkpoint_epoch{N}.pt`。

### 第三步：模型推理

对图中已有节点（含测试集）进行推理评估：

```bash
python evaluation/inference.py --ckpt ./fraud/checkpoint_epoch100.pt --verbose
```

- `--verbose` 输出前 20 条预测详情
- `--output_embeddings` 将节点嵌入保存为 `.npy` 文件

> SimSTC 是直推式（Transductive）模型，训练时图中包含所有文档节点。如需对新对话做精确预测，需将其加入 CSV 并重新运行预处理与训练流程。

### 第四步：鲁棒性评估

评估模型在语义扰动下的性能稳定性（修复后 PD 和 LFR 均接近零）。扰动策略源自诈骗话术的三种典型诱导手段：**C**（信任建立/权威声明）、**U**（紧迫感创造）、**E**（情感操纵），以及它们的组合 **CU** 和 **CUE**。

**生成扰动测试集**：

```bash
python evaluation/perturb_test.py
```

- 需要本地 Ollama 服务运行；诈骗样本由 LLM 精细改写，正常样本使用预定义模板随机插入干扰语句
- `--use_template_only` 可在无 Ollama 时退化到纯模板方式
- 输出每种策略对应的 `test_{strategy}.json` 至 `perturbed_data/`

**执行鲁棒性评估**：

```bash
python evaluation/evaluate_robustness.py --ckpt ./fraud/checkpoint_epoch100.pt
```

核心方案：**冻结** PMI 邻接矩阵与模型权重，仅重新计算扰动文本的 Query 关联边（TF-IDF），通过冻结模型前向传播获取新预测。输出 `robustness_results.json`，含以下指标：

| 指标 | 含义 |
|------|------|
| Acc / F1-Macro | 扰动后的分类性能 |
| PD（Performance Drop） | 性能衰减率，衡量扰动对模型的影响程度 |
| LFR（Label Flip Rate） | 标签翻转率，原正确预测中被扰动翻转为错误的比例 |
| Vocab Coverage | 扰动文本相对原始词汇表的覆盖率 |

**可视化鲁棒性结果**：

```bash
python tools/plot_results.py --results ./robustness_results.json --output ./figures/
```

生成四类图表：性能衰减率柱状图、Accuracy/F1 对比柱状图、混淆矩阵热力图、标签翻转率柱状图。

### 第五步：结果分析

```bash
# 查看标签分布
python tools/check_labels.py

# 多模型性能对比柱状图（SimSTC vs GIFT vs GPT-3.5）
python tools/res_table.py
```

## 实验结果

| 指标 | 修复前 | 修复后 |
|------|--------|--------|
| 干净 Acc | 97.2% | 94.6% |
| 干净 F1 | 97.2% | 94.6% |
| 扰动 Acc | 64.2% | **94.6%** |
| 扰动 F1 | 57.6% | **94.5%** |
| PD_Acc | 34.0% | **0.0%** |
| LFR | 34.0% | **≈ 0%** |

四层架构修复 + 差异化节点 Dropout 后，扰动鲁棒性从几乎失效提升至与干净测试持平，性能衰减率（PD）和标签翻转率（LFR）均降至接近零。

## 模型核心架构

SHINE 在包含四类节点的异构图上运行：

| 节点类型 | 含义 | 编码方式 |
|---------|------|---------|
| Query (0) | 对话文本 | 由辅助节点聚合得到表示 |
| Tag (1) | 粗粒度词性标签 | 双层 GCN（identity 模式），输入为单位矩阵 |
| Word (2) | 词语 | 双层 GCN（identity 模式），拼接 300 维词向量 |
| Entity (3) | 命名实体 | 双层 GCN（全特征模式），输入为 768 维 BERT [CLS] 嵌入 |

**边类型**（6 种邻接矩阵）：

- **Query-Tag / Query-Word / Query-Entity**：TF-IDF 加权的跨类型关联边
- **Tag-Tag / Word-Word**：基于 PMI（点互信息）的同类型共现边，仅保留正值
- **Entity-Entity**：BERT 嵌入余弦相似度矩阵（正值过滤）

**信息流**：

1. **GCN 编码**（含对称归一化）：辅助节点各自经过双层 GCN 编码，每层对邻接矩阵做 D^{-1/2}AD^{-1/2} 对称归一化（控制谱范数 ≤1，抑制噪声级联放大），编码过程中应用 Dropout 正则化
2. **温度 Softmax 聚合**：通过跨类型邻接矩阵聚合到 Query 节点。聚合前对 TF-IDF 边做温度缩放的逐行 softmax（温度 τ 为可学习参数，训练中自动调节——τ 越高聚合越平滑，对词变化越鲁棒）
3. **类型级注意力融合**：三路特征（Tag/Word/Entity）经 per-query 自适应注意力加权后拼接，受扰动的分支权重自动降低
4. **分类器**：三层 MLP（Linear→BN→ReLU→Dropout→Linear→BN→ReLU→Dropout→Linear），输出原始 logits（不使用 L2 归一化），配合 Label Smoothing 交叉熵损失

### 鲁棒性增强策略

针对原模型在语义扰动下性能大幅退化的问题（扰动 Acc 仅 64%，PD 达 34%），从架构四层对症修复：

| 层 | 原实现 | 问题 | 修复 |
|-----|---------|------|------|
| GCN 消息函数 | 原始邻接矩阵 | 谱半径失控，噪声级联放大 | 对称归一化 D^{-1/2}AD^{-1/2} |
| Query 聚合 | 定权 TF 求和 | 无法自适应忽略噪声邻居 | 可学习温度 Softmax 聚合 |
| 类型融合 | 等权 concat | 受扰分支拖累整体 | Per-query 自适应注意力加权 |
| 分类器 | 2 层 MLP + L2 Norm | 角分类对小偏移敏感 | 3 层 MLP，去 L2 Norm + Label Smoothing |

**训练时增强**：差异化节点 Dropout——每 epoch 随机屏蔽 20% 的词节点（仅在聚合时，GCN 计算保持完整图），强制模型学习邻居冗余性，不对单一关键词产生依赖。

## 引用

本项目基于以下工作：

- **SHINE**: Wang et al., "SHINE: Simple Heterogeneous Information Network Embedding"
- **SimSTC**: "Simple Short Text Classification with Heterogeneous Graph Neural Networks"

感谢原始作者的开源贡献。
