# 替换 jieba 为 HanLP 2.x（基于官方文档更新版）

## 任务概述
将项目中两个文件的 jieba 依赖替换为 HanLP 2.x，使用其多任务联合模型实现分词、POS 标注和 NER 实体识别。

**重要**：根据官方文档 `tok_mtl.ipynb`，HanLP 2.x 使用多任务联合模型（MTL），一个模型可完成多个任务，通过 `tasks` 参数选择。

## 修改文件清单

### 1. 更新 requirements.txt
- 删除 `jieba==0.42.1`（第18行）
- 添加 `hanlp>=2.1.0`

### 2. 修改 preprocessing/preprocess_fraud.py

#### 2.1 替换导入语句（第25-27行）
```python
# 删除
import jieba.posseg as pseg

# 替换为
import hanlp
```

#### 2.1.1 添加全局 HanLP 模型初始化（在配置参数区域后，约第46行后添加）
```python
# ============================================================
# HanLP 全局模型（延迟加载）
# ============================================================
HANLP_MODEL = None

def get_hanlp_model():
    """延迟加载 HanLP 多任务联合模型"""
    global HANLP_MODEL
    if HANLP_MODEL is None:
        print('[HanLP] 加载多任务联合模型（首次使用会下载模型，请耐心等待）...')
        # 使用 CLOSE 多任务模型：分词+词性+NER 等
        HANLP_MODEL = hanlp.load(hanlp.pretrained.mtl.CLOSE_TOK_POS_NER_SRL_DEP_SDP_CON_ELECTRA_BASE_ZH)
        print('[HanLP] 模型加载完成')
    return HANLP_MODEL
```

#### 2.2 修改 chinese_tokenize 函数（第94-100行）
```python
def chinese_tokenize(text):
    """中文分词 + POS标注（使用HanLP）"""
    hanlp_model = get_hanlp_model()
    
    # 执行分词+POS标注任务
    # tok/coarse 返回粗粒度分词结果
    # pos 返回词性标注结果
    result = hanlp_model(text, tasks=['tok/coarse', 'pos'])
    
    words, tags = [], []
    # 获取分词和词性结果
    word_list = result['tok/coarse']
    pos_list = result['pos']
    
    for w, t in zip(word_list, pos_list):
        w = w.strip()
        if w:
            words.append(w)
            tags.append(coarse_pos(t))
    return words, tags
```

**关键变更（根据官方文档）**：
1. HanLP 使用多任务联合模型，一个模型完成多个任务
2. 通过 `tasks` 参数指定需要的任务：`'tok/coarse'`（粗粒度分词）、`'pos'`（词性标注）
3. 返回结果是字典格式，通过任务名获取结果
4. **注意**：官方文档提到"Native API的输入单位限定为句子"，但实际测试表明短文本可直接处理

#### 2.3 替换 extract_entities 函数（第105-118行）
```python
def extract_entities(text):
    """基于 HanLP NER 的实体提取"""
    hanlp_model = get_hanlp_model()
    
    # 执行 NER 任务
    result = hanlp_model(text, tasks='ner')
    
    entities = []
    # ner 返回格式：[(实体文本, 实体类型), ...]
    ner_result = result['ner']
    for entity, entity_type in ner_result:
        entities.append(entity)
    
    return list(set(entities))
```

**关键变更（根据官方文档）**：
1. 使用同一个多任务模型，通过 `tasks='ner'` 执行命名实体识别
2. NER 返回格式为列表，每个元素是 `(实体文本, 实体类型)` 的元组
3. HanLP CLOSE 模型识别的实体类型包括：人名、地名、机构名等

#### 2.4 调整 POS_COARSE_MAP（第51-70行）
根据 HanLP CTB6 词性标注集更新映射表：
```python
POS_COARSE_MAP = {
    # 名词类
    'NN': 'n', 'NR': 'n', 'NS': 'n', 'NT': 'n', 'NX': 'n', 'NP': 'n',  # 各种名词
    # 动词类  
    'VV': 'v', 'VC': 'v', 'VE': 'v', 'VA': 'v', 'VD': 'v', 'VL': 'v', 'VH': 'v', 'VS': 'v',  # 各种动词
    # 形容词类
    'VA': 'a', 'JJ': 'a',  # 形容词
    # 代词
    'PN': 'r', 'IP': 'r',  # 代词
    # 副词
    'AD': 'd',  # 副词
    # 介词
    'P': 'p', 'PP': 'p',  # 介词
    # 连词
    'CC': 'c',  # 连词
    # 数量词
    'CD': 'm', 'OD': 'm',  # 数词
    # 量词
    'M': 'q', 'CL': 'q',  # 量词
    # 方位词
    'LB': 'f', 'LC': 'f',  # 方位词
    # 时间词
    'T': 't',  # 时间词
    # 助词
    'AS': 'u', 'DEC': 'u', 'DER': 'u', 'ETC': 'u', 'SP': 'u',  # 助词
    # 语气词
    'SP': 'y',  # 语气词
    # 叹词
    'IJ': 'e',  # 叹词
    # 拟声词
    'ON': 'o',  # 拟声词
    # 标点
    'PU': 'w',  # 标点符号
    # 其他
    'JJ': 'x', 'FW': 'x',  # 其他
    'ENG': 'eng',  # 英文
}
```

**参考**：HanLP CTB6 词性标注集完整列表，确保覆盖所有可能的标签。

### 3. 修改 evaluation/evaluate_robustness.py

#### 3.1 替换导入语句（第31-32行）
```python
# 删除
import jieba
import jieba.posseg as pseg

# 替换为
import hanlp
```

#### 3.1.1 添加全局 HanLP 模型初始化（在 POS_COARSE_MAP 后添加）
```python
# ============================================================
# HanLP 全局模型（延迟加载）
# ============================================================
HANLP_MODEL = None

def get_hanlp_model():
    """延迟加载 HanLP 多任务联合模型"""
    global HANLP_MODEL
    if HANLP_MODEL is None:
        print('[HanLP] 加载多任务联合模型...')
        HANLP_MODEL = hanlp.load(hanlp.pretrained.mtl.CLOSE_TOK_POS_NER_SRL_DEP_SDP_CON_ELECTRA_BASE_ZH)
    return HANLP_MODEL
```

#### 3.2 修改分词函数（约第150-156行）
找到使用 `pseg.cut` 的位置，替换为：
```python
def chinese_tokenize(text):
    """中文分词 + POS标注（使用HanLP）"""
    hanlp_model = get_hanlp_model()
    result = hanlp_model(text, tasks=['tok/coarse', 'pos'])
    
    words, tags = [], []
    word_list = result['tok/coarse']
    pos_list = result['pos']
    
    for w, t in zip(word_list, pos_list):
        w = w.strip()
        if w:
            words.append(w)
            tags.append(coarse_pos(t))
    return words, tags
```

### 4. 测试验证

#### 4.1 安装 HanLP
```bash
pip install hanlp>=2.1.0
```

#### 4.2 首次运行注意事项
- HanLP CLOSE 多任务模型首次使用时会自动下载（约几百MB）
- 模型会缓存到 `~/.hanlp` 目录
- 下载完成后会自动加载，后续使用无需重新下载
- 建议在代码中添加模型加载的进度提示（已在 `get_hanlp_model()` 中添加）

#### 4.3 运行测试
```bash
python preprocessing/preprocess_fraud.py
```

观察：
- 分词结果是否正确
- POS 标签映射是否完整（是否有未映射的标签）
- NER 实体提取是否工作正常
- 输出数据结构是否与原来一致
- 模型加载时间和内存占用

## 关键技术点（根据官方文档）

### HanLP 模型选择
- **多任务联合模型**: `hanlp.pretrained.mtl.CLOSE_TOK_POS_NER_SRL_DEP_SDP_CON_ELECTRA_BASE_ZH`
  - 一个模型同时完成：分词(TOK)、词性标注(POS)、命名实体识别(NER)、语义角色标注(SRL)、依存句法分析(DEP)、语义依存分析(SDP)、成分句法分析(CON)
  - 基于 ELECTRA-BASE 架构
  - 通过 `tasks` 参数选择需要的任务
  - 优势：只需加载一次模型，可复用多个任务，减少内存占用

### 任务调用方式（根据官方文档）
```python
# 加载模型一次
HanLP = hanlp.load(hanlp.pretrained.mtl.CLOSE_TOK_POS_NER_SRL_DEP_SDP_CON_ELECTRA_BASE_ZH)

# 分词（粗粒度）
result = HanLP('文本', tasks='tok/coarse')

# 分词（细粒度）
result = HanLP('文本', tasks='tok/fine')

# 词性标注
result = HanLP('文本', tasks='pos')

# 命名实体识别
result = HanLP('文本', tasks='ner')

# 同时执行多个任务
result = HanLP('文本', tasks=['tok/coarse', 'pos', 'ner'])
```

### 兼容性保证
- 确保输出的 `words`、`tags`、`entities` 格式与原代码完全一致
- 保持 `coarse_pos()` 映射函数的接口不变
- 确保 `extract_entities()` 返回 `list(set(entities))` 去重格式

### 性能优化
- HanLP 模型加载较慢，应全局只加载一次
- 使用延迟加载模式（首次调用时加载）
- 多任务联合模型比加载多个独立模型更节省内存

## 风险评估

### 可能的问题
1. **首次下载模型较大**：CLOSE 多任务模型基于 ELECTRA-BASE，下载约几百MB，首次运行需要耐心等待
2. **多句文本处理**：根据官方文档，"Native API的输入单位限定为句子"，如果 `parse_dialogue` 返回的文本包含多句，可能需要先分句
3. **内存占用**：ELECTRA-BASE 模型比 jieba 占用更多内存，但因为是多任务联合模型，比加载多个独立模型更省内存
4. **POS 标签体系差异**：CTB6 标签与 jieba 不同，需确保映射表完整
5. **NER 实体类型**：HanLP NER 主要识别人名、地名、机构名等，不包含电话号码、金额等特定实体

### 关键注意事项
- **分句要求**：根据官方文档，HanLP 输入单位是句子，需在调用 HanLP 前对长文本分句（如需要）
- **任务名称**：使用 `'tok/coarse'`（粗分）、`'tok/fine'`（细分）、`'pos'`、`'ner'` 等
- **返回格式**：多任务返回字典，通过 `result['task_name']` 获取结果

### 回退方案
如果 HanLP 不满足需求，可：
- 保留 jieba 作为备选
- 使用条件判断切换分词器
- 混合使用（HanLP 分词 + 正则提取特定实体如电话、金额等）
