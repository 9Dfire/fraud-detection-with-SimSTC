
[Step 1] 读取CSV数据
  训练集: 14363 条
  测试集: 2677 条

[Step 2] 分词、POS标注、实体提取
  [Cache Hit] 加载分词缓存，跳过Step 2

[Step 3] 构建词汇表
  词汇表大小: 8881 (过滤频次<5)
  POS标签种类: 17 -> ['a', 'c', 'd', 'e', 'eng', 'f', 'm', 'n', 'o', 'p', 'q', 'r', 't', 'u', 'v', 'x', 'y']
  实体数量: 1081

[Step 4] 构建索引和标签

[Step 5] 计算PMI邻接矩阵
  Word PMI...
  Word PMI 形状: (8881, 8881), 非零元素: 822449
  POS PMI...
  POS PMI 形状: (17, 17)

[Step 6] 计算Query关联矩阵
  Query-Word TF-IDF...
D:\SimSTC-main\.venv\Lib\site-packages\sklearn\feature_extraction\text.py:1379: UserWarning: Upper case characters found in vocabulary while 'lowercase' is True. These entries will not be matched with any documents
  warnings.warn(
  Query-Word 形状: (17040, 8881)
  Query-Tag TF-IDF...
  Query-Tag 形状: (17040, 17)
  Query-Entity 形状: (17040, 1081)

[Step 7] 加载词向量
[WordEmb] 使用随机初始化词向量
  词向量形状: (8881, 300)

[Step 8] BERT实体编码
[EntityEmb] 使用 BERT (bert-base-chinese) 编码 1081 个实体...
Loading weights: 100%|███████████████████████████| 199/199 [00:00<00:00, 29712.95it/s]
[transformers] BertModel LOAD REPORT from: bert-base-chinese
Key                                        | Status     |  |
-------------------------------------------+------------+--+-
cls.predictions.transform.dense.bias       | UNEXPECTED |  |
cls.predictions.decoder.weight             | UNEXPECTED |  |
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  |
cls.predictions.transform.dense.weight     | UNEXPECTED |  |
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  |
cls.seq_relationship.weight                | UNEXPECTED |  |
cls.predictions.bias                       | UNEXPECTED |  |
cls.seq_relationship.bias                  | UNEXPECTED |  |

Notes:
- UNEXPECTED:   can be ignored when loading from different task/architecture; not ok if you expect identical arch.

BERT Entity Encoding: 100%|███████████████████████████| 17/17 [00:03<00:00,  4.68it/s]
  实体嵌入形状: (1081, 768)

[Step 9] 保存数据

[完成] 所有数据已保存到 data/fraud_data/
  训练样本: 14363, 测试样本: 2677
  词汇: 8881, POS: 17, 实体: 1081

[Baseline Evaluation]
  Baseline Acc: 0.9552
  Baseline F1:  0.9551
  