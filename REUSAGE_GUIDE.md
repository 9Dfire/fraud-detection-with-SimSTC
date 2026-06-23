# SimSTC 模型复用指南

## 概述

SimSTC 是一个基于图神经网络（GNN）和三视图对比学习的短文本分类框架。本文档说明如何训练、保存和复用模型。

## 重要说明

> ⚠️ **Transductive（直推式）模型**
> 
> 本模型是 Transductive 的，意味着：
> - 训练时，图中包含所有文档（train + valid + test）
> - 模型学到的是图中每个节点的表示，而非通用的文本编码器
> - 推理时使用训练时构建的图，对图中的 test_idx 做预测
> - 如需对**全新文本**分类，需要将新文本加入图并重新预处理

## 快速开始

### 1. 训练模型

```bash
# 使用 snippets 数据集训练
python train.py --dataset snippets --max_epoch 50

# 使用 MR 数据集训练
python train.py --dataset mr --max_epoch 50
```

训练过程中，每当验证集准确率提升时，会自动保存 checkpoint 到：
- `./snippets/checkpoint_best.pt`（最佳验证集模型）
- `./snippets/checkpoint_epoch50.pt`（最终模型）

### 2. 推理/评估

```bash
# 对测试集做预测
python inference.py --dataset snippets --ckpt ./snippets/checkpoint_best.pt

# 详细输出
python inference.py --dataset snippets --ckpt ./snippets/checkpoint_best.pt --verbose

# 同时输出节点嵌入
python inference.py --dataset snippets --ckpt ./snippets/checkpoint_best.pt --output_embeddings
```

### 3. 在代码中使用

```python
import torch
from inference import SimSTCModel

# 加载模型
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
model = SimSTCModel.from_checkpoint(
    ckpt_path='./snippets/checkpoint_best.pt',
    data_path='./data/snippets_data/',
    device=device
)

# 对测试集预测
predictions = model.predict(indices=model.test_idx)

# 评估性能
results = model.evaluate(model.test_idx)
print(f"Accuracy: {results['acc']:.4f}")
print(f"F1-Macro: {results['f1_macro']:.4f}")

# 获取节点嵌入
embeddings = model.get_embeddings(indices=model.test_idx)
```

## Checkpoint 内容

保存的 checkpoint 包含：

| 字段 | 说明 |
|------|------|
| `model_state_dict` | SHINE 模型权重 |
| `cls_state_dict` | 分类器权重 |
| `ucl_state_dict` | 对比学习模块权重 |
| `in_features_dim` | 输入特征维度 |
| `out_features_dim` | 输出特征维度 |
| `label_num` | 类别数 |
| `nums_node` | 各类型节点数量 |
| `train_idx` | 训练集索引 |
| `valid_idx` | 验证集索引 |
| `test_idx` | 测试集索引 |
| `labels` | 所有标签 |

## 文件结构

```
SimSTC-main/
├── train.py           # 训练入口（已修改，自动保存 checkpoint）
├── inference.py       # 推理脚本（新增）
├── Trainer.py         # 训练器（已修改，新增 save_checkpoint）
├── model.py           # SHINE 模型定义
├── CL.py              # 分类器和对比学习模块
├── GCN.py             # GCN 层定义
├── utils.py           # 工具函数
├── preprocess.py      # 数据预处理
├── data/              # 预处理后的数据
│   ├── snippets_data/
│   └── mr_data/
└── snippets/          # 训练产物（新增）
    ├── checkpoint_best.pt
    └── checkpoint_epoch50.pt
```

## 如何对新文本做预测

由于模型是 Transductive 的，对新文本预测需要以下步骤：

1. **准备新文本数据**
   ```python
   new_texts = ["This is a new text to classify", ...]
   new_labels = [0, ...]  # 占位标签
   ```

2. **将新文本加入原始数据集**
   - 编辑 `original_datasets/Snippets/snippets_split.json`
   - 将新文本加入 `test` 字段

3. **重新预处理**
   ```bash
   python preprocess.py --dataset_name snippets --aug_type context
   ```

4. **重新训练或微调**
   ```bash
   python train.py --dataset snippets --max_epoch 50
   ```

5. **对新文本索引做预测**
   ```python
   # 新文本的索引在 model.test_idx 的末尾
   new_text_indices = model.test_idx[-len(new_texts):]
   predictions = model.predict(indices=new_text_indices)
   ```

## 性能优化建议

1. **减少预处理时间**：如果只是添加少量新文本，可以只对新文本做预处理，然后增量更新图

2. **Inductive 扩展**：如果需要真正的 Inductive 推理，可以：
   - 只使用 `Classifier` 部分
   - 用 GloVe/BERT 直接编码新文本
   - 跳过 GNN 部分（会损失性能）

## 常见问题

**Q: 为什么推理需要原始数据？**
A: 模型是 Transductive 的，推理时需要重建图结构。

**Q: 可以导出 ONNX 或 TorchScript 吗？**
A: 由于模型依赖稀疏张量和自定义 GCN，导出可能需要额外适配。

**Q: 如何调整超参数？**
A: 查看 `train.py` 中的 argparse 参数，如 `--hidden_size`, `--lr`, `--drop_out` 等。
