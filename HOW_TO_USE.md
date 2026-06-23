# SimSTC 使用说明

## ✅ 测试结果

已成功训练模型并保存 checkpoint：

| 文件 | 说明 |
|------|------|
| `snippets/checkpoint_epoch5.pt` | Epoch 5 模型 |
| `snippets/checkpoint_epoch10.pt` | **最佳验证集模型** (推荐使用) |
| `snippets/checkpoint_epoch20.pt` | 最终模型 |

**测试集性能 (Epoch 10)**:
- Accuracy: 81.89%
- F1-Macro: 80.26%

---

## 🚀 如何输入文本进行预测

### 方法 1: 命令行预测

```bash
# 预测单个文本
python predict_text.py --text "The library has many books"

# 从文件批量预测
python predict_text.py --file input.txt

# 交互模式
python predict_text.py --interactive
```

### 方法 2: 在代码中使用

```python
from inference import SimSTCModel
import torch

# 加载模型
device = torch.device('cpu')
model = SimSTCModel.from_checkpoint(
    ckpt_path='./snippets/checkpoint_epoch10.pt',
    data_path='./data/snippets_data/',
    device=device
)

# 对测试集预测
predictions = model.predict(indices=model.test_idx)

# 评估
results = model.evaluate(model.test_idx)
print(f"Accuracy: {results['acc']:.4f}")
```

---

## 📊 Snippets 数据集类别

| 类别 ID | 示例主题 |
|---------|----------|
| 0 | 科学、学术、研究 |
| 1 | 出版、媒体 |
| 2 | - |
| 3 | - |
| 4 | 历史、百科 |
| 5 | 游戏、娱乐 |
| 6 | - |
| 7 | - |

---

## ⚠️ 重要说明

**SimSTC 是 Transductive (直推式) 模型**，这意味着：

1. **当前预测方式**: 基于相似度匹配，找到与新文本最相似的训练样本
2. **精确预测**: 需要将新文本加入图中重新训练

### 如何对新文本做精确预测

1. 将新文本添加到 `original_datasets/Snippets/snippets_split.json`
2. 重新预处理：
   ```bash
   python preprocess.py --dataset_name snippets --aug_type context
   ```
3. 重新训练：
   ```bash
   python train.py --dataset snippets --max_epoch 20
   ```

---

## 📁 项目结构

```
SimSTC-main/
├── train.py           # 训练脚本
├── inference.py       # 模型推理 (对已有数据)
├── predict_text.py    # 文本预测 (新文本)
├── Trainer.py         # 训练器 (含 save_checkpoint)
├── model.py           # SHINE 模型
├── CL.py              # 分类器 + 对比学习
├── GCN.py             # GCN 层
├── snippets/          # 训练产物
│   └── checkpoint_epoch10.pt  # 最佳模型
└── data/snippets_data/  # 预处理数据
```
