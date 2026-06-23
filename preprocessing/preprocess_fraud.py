"""
preprocess_fraud.py - 中文诈骗对话数据预处理

将两个独立CSV（训练集、测试集）转换为SimSTC所需的图结构数据。

用法:
    直接修改文件顶部的配置参数，然后运行:
    python preprocess_fraud.py

生成文件:
    adj_query2tag.pkl, adj_tag.pkl, adj_query2word.pkl, adj_word.pkl,
    adj_query2entity.pkl, entity_emb.pkl, word_emb.pkl,
    labels.json, train_idx.json, test_idx.json
"""

import json
import numpy as np
import pickle as pkl
import math
import re
import os
from collections import defaultdict
from scipy.sparse import coo_matrix
from tqdm import tqdm

import jieba
import jieba.posseg as pseg

# ============================================================
# 项目根目录（preprocessing/ 的上一级）
# ============================================================
import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ============================================================
# 配置参数（在此处修改）
# ============================================================
TRAIN_CSV = os.path.join(PROJECT_ROOT, 'data', '训练集结果.csv')   # 训练集CSV路径
TEST_CSV = os.path.join(PROJECT_ROOT, 'data', '测试集结果.csv')   # 测试集CSV路径
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'data', 'fraud_data') + os.sep  # 输出目录
WORD_EMB_PATH = None                         # Tencent中文词向量路径（None则随机初始化）
BERT_MODEL = 'bert-base-chinese'             # BERT模型名称
MIN_FREQ = 5                                 # 最低词频阈值
WINDOW_SIZE = 5                              # PMI滑动窗口大小
USE_CACHE = True                             # 是否使用中间缓存（断点续跑）
CACHE_FILE = os.path.join(PROJECT_ROOT, 'data', 'fraud_data', '_cache_step2.pkl')  # 中间缓存文件路径

# ============================================================
# POS 粗粒度合并映射（中文jieba ~100+种 -> ~15类）
# ============================================================
POS_COARSE_MAP = {
    'n': 'n', 'nr': 'n', 'ns': 'n', 'nt': 'n', 'nz': 'n', 'ng': 'n',  # 名词
    'v': 'v', 'vd': 'v', 'vn': 'v', 'vg': 'v',                         # 动词
    'a': 'a', 'ad': 'a', 'an': 'a', 'ag': 'a',                         # 形容词
    'r': 'r',                                                             # 代词
    'd': 'd',                                                             # 副词
    'p': 'p',                                                             # 介词
    'c': 'c',                                                             # 连词
    'm': 'm',                                                             # 数量词
    'q': 'q',                                                             # 量词
    'f': 'f',                                                             # 方位词
    't': 't',                                                             # 时间词
    'u': 'u',                                                             # 助词
    'y': 'y',                                                             # 语气词
    'e': 'e',                                                             # 叹词
    'o': 'o',                                                             # 拟声词
    'w': 'w',                                                             # 标点
    'x': 'x',                                                             # 非语素字/特殊
    'eng': 'eng',                                                         # 英文
    'PER': 'PER', 'LOC': 'LOC', 'ORG': 'ORG',                          # NER实体类型
}


def coarse_pos(tag):
    """将细粒度POS标签映射为粗粒度"""
    return POS_COARSE_MAP.get(tag, 'x')


# ============================================================
# 文本处理函数
# ============================================================
def parse_dialogue(raw_text):
    """
    解析 left:/right: 格式的对话文本。
    返回拼接后的连续文本（保留角色标记）。
    """
    if not isinstance(raw_text, str):
        return ''
    text = re.sub(r'left:', '[LEFT]', raw_text)
    text = re.sub(r'right:', '[RIGHT]', text)
    return text.strip()


def chinese_tokenize(text):
    """中文分词 + POS标注"""
    words, tags = [], []
    for w, t in pseg.cut(text):
        w = w.strip()
        if w:
            words.append(w)
            tags.append(coarse_pos(t))
    return words, tags


def extract_entities(text):
    """基于正则的中文实体提取"""
    entities = []
    # 电话号码（中国大陆手机号）
    entities.extend(re.findall(r'1[3-9]\d{9}', text))
    # 固定电话号码
    entities.extend(re.findall(r'0\d{2,3}[-\s]?\d{7,8}', text))
    # 金额
    entities.extend(re.findall(r'\d+(?:\.\d+)?(?:元|万元|块|万|千|百)', text))
    # 银行卡号（16-19位数字）
    entities.extend(re.findall(r'\d{16,19}', text))
    # 身份证号
    entities.extend(re.findall(r'[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx]', text))
    return list(set(entities))


# ============================================================
# PMI 计算（与原 preprocess.py 一致）
# ============================================================
def compute_PMI(inputs, mapping, window_size=5, sparse=True):
    """计算PMI邻接矩阵"""
    W_ij = np.zeros([len(mapping), len(mapping)], dtype=np.float64)
    W_i = np.zeros([len(mapping)], dtype=np.float64)
    W_count = 0
    for one in inputs:
        word_list = one.split(' ')
        if len(word_list) - window_size < 0:
            window_num = 1
        else:
            window_num = len(word_list) - window_size + 1
        for i in range(window_num):
            W_count += 1
            context = list(set(word_list[i:i + window_size]))
            while '' in context:
                context.remove('')
            for j in range(len(context)):
                if context[j] not in mapping:
                    continue
                W_i[mapping[context[j]]] += 1
                for k in range(j + 1, len(context)):
                    if context[k] not in mapping:
                        continue
                    W_ij[mapping[context[j]], mapping[context[k]]] += 1
                    W_ij[mapping[context[k]], mapping[context[j]]] += 1
    if sparse:
        rows, columns, data = [], [], []
        for i in range(len(mapping)):
            rows.append(i)
            columns.append(i)
            data.append(1)
            tmp = [ele for ele in np.nonzero(W_ij[i])[0] if ele > i]
            for j in tmp:
                value = math.log(W_ij[i, j] * W_count / (W_i[i] * W_i[j] + 1e-9))
                if value > 0:
                    rows.append(i)
                    columns.append(j)
                    data.append(value)
                    rows.append(j)
                    columns.append(i)
                    data.append(value)
        PMI_adj = coo_matrix((data, (rows, columns)), shape=(len(mapping), len(mapping)))
    else:
        PMI_adj = np.zeros([len(mapping), len(mapping)], dtype=np.float64)
        for i in range(len(mapping)):
            PMI_adj[i, i] = 1
            tmp = [ele for ele in np.nonzero(W_ij[i])[0] if ele > i]
            for j in tmp:
                pmi = math.log(W_ij[i, j] * W_count / (W_i[i] * W_i[j] + 1e-9))
                if pmi > 0:
                    PMI_adj[i, j] = pmi
                    PMI_adj[j, i] = pmi
    return PMI_adj


def tf_idf_transform(inputs, mapping, sparse=False):
    """TF-IDF变换"""
    from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
    vectorizer = CountVectorizer(vocabulary=mapping)
    tf_idf_transformer = TfidfTransformer()
    tf_idf = tf_idf_transformer.fit_transform(vectorizer.fit_transform(inputs))
    weight = tf_idf.toarray()
    return coo_matrix(weight) if sparse else weight


# ============================================================
# 词向量加载
# ============================================================
def load_word_embeddings(word_nodes, emb_path=None, dim=300):
    """
    加载词向量。优先尝试Tencent中文词向量，否则随机初始化。
    """
    if emb_path and os.path.exists(emb_path):
        print(f'[WordEmb] 从 {emb_path} 加载词向量...')
        # Tencent词向量格式: 首行 "vocab_size dim"，后续每行 "word v1 v2 ..."
        word2vec = {}
        with open(emb_path, 'r', encoding='utf-8') as f:
            header = f.readline()
            for line in f:
                parts = line.strip().split()
                if len(parts) > dim:
                    word = parts[0]
                    vec = [float(x) for x in parts[1:dim + 1]]
                    word2vec[word] = vec
        embs = []
        miss = 0
        for w in word_nodes:
            if w in word2vec:
                embs.append(word2vec[w])
            else:
                embs.append(np.zeros(dim, dtype=np.float64))
                miss += 1
        print(f'[WordEmb] 命中: {len(word_nodes)-miss}, 未命中: {miss}')
        return np.array(embs, dtype=np.float64)
    else:
        print('[WordEmb] 使用随机初始化词向量')
        return np.random.randn(len(word_nodes), dim).astype(np.float64) * 0.01


# ============================================================
# 实体嵌入（BERT编码）
# ============================================================
def encode_entities_bert(entity_names, model_name='bert-base-chinese', dim=768):
    """用BERT编码实体名称"""
    from transformers import BertTokenizer, BertModel
    import torch
    print(f'[EntityEmb] 使用 BERT ({model_name}) 编码 {len(entity_names)} 个实体...')
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertModel.from_pretrained(model_name)
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    embs = []
    batch_size = 64
    for start in tqdm(range(0, len(entity_names), batch_size), desc='BERT Entity Encoding'):
        batch = entity_names[start:start + batch_size]
        inputs = tokenizer(batch, return_tensors='pt', padding=True, truncation=True, max_length=32)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            cls_embs = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        embs.extend(cls_embs)
    return np.array(embs)


# ============================================================
# 主预处理流程
# ============================================================
def preprocess(train_csv_path, test_csv_path, output_dir, word_emb_path=None,
               bert_model='bert-base-chinese', min_freq=5, window_size=5):
    import pandas as pd

    os.makedirs(output_dir, exist_ok=True)

    # 1. 读取数据
    print('='*60)
    print('[Step 1] 读取CSV数据')
    df_train = pd.read_csv(train_csv_path)
    df_test = pd.read_csv(test_csv_path)
    print(f'  训练集: {len(df_train)} 条')
    print(f'  测试集: {len(df_test)} 条')

    # 提取文本和标签
    train_texts_raw = df_train['specific_dialogue_content'].fillna('').tolist()
    test_texts_raw = df_test['specific_dialogue_content'].fillna('').tolist()
    train_labels = df_train['is_fraud'].fillna(0).astype(int).tolist()
    test_labels = df_test['is_fraud'].fillna(0).astype(int).tolist()

    # 解析对话
    train_texts = [parse_dialogue(t) for t in train_texts_raw]
    test_texts = [parse_dialogue(t) for t in test_texts_raw]

    all_texts = train_texts + test_texts
    all_labels = train_labels + test_labels
    n_train = len(train_texts)
    n_test = len(test_texts)
    n_total = n_train + n_test

    # 2. 分词、POS标注、NER
    print('='*60)
    print('[Step 2] 分词、POS标注、实体提取')
    word_freq = defaultdict(int)
    all_words_list = []     # 每条文本的分词结果（空格连接）
    all_tags_list = []      # 每条文本的POS序列（空格连接）
    all_entities_list = []  # 每条文本的实体列表

    # 断点恢复：检查是否有分词缓存
    cache_path = os.path.join(output_dir, '_cache_step2.pkl')
    if USE_CACHE and os.path.exists(cache_path):
        print('  [Cache Hit] 加载分词缓存，跳过Step 2')
        cache = pkl.load(open(cache_path, 'rb'))
        all_words_list = cache['all_words_list']
        all_tags_list = cache['all_tags_list']
        all_entities_list = cache['all_entities_list']
        word_freq = cache['word_freq']
    else:
        for text in tqdm(all_texts, desc='Tokenizing'):
            words, tags = chinese_tokenize(text)
            entities = extract_entities(text)
            all_words_list.append(' '.join(words))
            all_tags_list.append(' '.join(tags))
            all_entities_list.append(entities)
            for w in words:
                word_freq[w] += 1
        # 保存分词缓存
        os.makedirs(output_dir, exist_ok=True)
        pkl.dump({
            'all_words_list': all_words_list,
            'all_tags_list': all_tags_list,
            'all_entities_list': all_entities_list,
            'word_freq': dict(word_freq),
        }, open(cache_path, 'wb'))
        print(f'  [Cache Saved] 分词缓存已保存到 {cache_path}')

    # 3. 构建词汇表（过滤低频词）
    print('='*60)
    print('[Step 3] 构建词汇表')
    stopwords = {'', ' ', '[LEFT]', '[RIGHT]'}
    word_nodes = []
    words_mapping = {}
    for w, cnt in word_freq.items():
        if cnt >= min_freq and w not in stopwords:
            words_mapping[w] = len(word_nodes)
            word_nodes.append(w)
    print(f'  词汇表大小: {len(word_nodes)} (过滤频次<{min_freq})')

    # 4. 构建POS标签表
    tag_set = set()
    for tag_seq in all_tags_list:
        tag_set.update(tag_seq.split())
    tag_nodes = sorted(list(tag_set))
    tags_mapping = {t: i for i, t in enumerate(tag_nodes)}
    print(f'  POS标签种类: {len(tag_nodes)} -> {tag_nodes}')

    # 5. 构建实体表
    entity_set = set()
    for ents in all_entities_list:
        entity_set.update(ents)
    entity_nodes = sorted(list(entity_set))
    entity_mapping = {e: i for i, e in enumerate(entity_nodes)}
    print(f'  实体数量: {len(entity_nodes)}')

    # 6. 构建索引和标签
    print('='*60)
    print('[Step 4] 构建索引和标签')
    train_idx = list(range(n_train))
    test_idx = list(range(n_train, n_total))
    labels = all_labels

    # 7. 计算PMI邻接矩阵
    print('='*60)
    print('[Step 5] 计算PMI邻接矩阵')
    print('  Word PMI...')
    adj_word = compute_PMI(all_words_list, words_mapping, window_size=window_size, sparse=True)
    print(f'  Word PMI 形状: {adj_word.shape}, 非零元素: {adj_word.nnz}')

    print('  POS PMI...')
    adj_tag = compute_PMI(all_tags_list, tags_mapping, window_size=window_size, sparse=False)
    print(f'  POS PMI 形状: {adj_tag.shape}')

    # 8. Query-Word / Query-Tag TF-IDF
    print('='*60)
    print('[Step 6] 计算Query关联矩阵')
    print('  Query-Word TF-IDF...')
    adj_query2word = tf_idf_transform(all_words_list, words_mapping, sparse=True)
    print(f'  Query-Word 形状: {adj_query2word.shape}')

    print('  Query-Tag TF-IDF...')
    adj_query2tag = tf_idf_transform(all_tags_list, tags_mapping, sparse=False)
    print(f'  Query-Tag 形状: {adj_query2tag.shape}')

    # 9. Query-Entity 关联矩阵
    print('  Query-Entity 关联...')
    ent_rows, ent_cols, ent_data = [], [], []
    for i, ents in enumerate(all_entities_list):
        for e in set(ents):
            if e in entity_mapping:
                ent_rows.append(i)
                ent_cols.append(entity_mapping[e])
                ent_data.append(1)
    adj_query2entity = coo_matrix(
        (ent_data, (ent_rows, ent_cols)),
        shape=(n_total, len(entity_nodes))
    )
    print(f'  Query-Entity 形状: {adj_query2entity.shape}')

    # 10. 词向量
    print('='*60)
    print('[Step 7] 加载词向量')
    word_emb = load_word_embeddings(word_nodes, word_emb_path, dim=300)
    print(f'  词向量形状: {word_emb.shape}')

    # 11. 实体嵌入（BERT）
    print('='*60)
    print('[Step 8] BERT实体编码')
    if len(entity_nodes) > 0:
        entity_emb = encode_entities_bert(entity_nodes, bert_model)
    else:
        entity_emb = np.zeros((0, 768), dtype=np.float64)
    print(f'  实体嵌入形状: {entity_emb.shape}')

    # 12. 保存
    print('='*60)
    print('[Step 9] 保存数据')
    pkl.dump(adj_word, open(os.path.join(output_dir, 'adj_word.pkl'), 'wb'))
    pkl.dump(adj_tag, open(os.path.join(output_dir, 'adj_tag.pkl'), 'wb'))
    pkl.dump(adj_query2word, open(os.path.join(output_dir, 'adj_query2word.pkl'), 'wb'))
    pkl.dump(adj_query2tag, open(os.path.join(output_dir, 'adj_query2tag.pkl'), 'wb'))
    pkl.dump(adj_query2entity, open(os.path.join(output_dir, 'adj_query2entity.pkl'), 'wb'))
    pkl.dump(entity_emb, open(os.path.join(output_dir, 'entity_emb.pkl'), 'wb'))
    pkl.dump(word_emb, open(os.path.join(output_dir, 'word_emb.pkl'), 'wb'))
    with open(os.path.join(output_dir, 'labels.json'), 'w', encoding='utf-8') as f:
        json.dump(labels, f)
    with open(os.path.join(output_dir, 'train_idx.json'), 'w', encoding='utf-8') as f:
        json.dump(train_idx, f)
    with open(os.path.join(output_dir, 'test_idx.json'), 'w', encoding='utf-8') as f:
        json.dump(test_idx, f)

    # 额外保存词汇表信息（供扰动推理使用）
    vocab_info = {
        'word_nodes': word_nodes,
        'words_mapping': words_mapping,
        'tag_nodes': tag_nodes,
        'tags_mapping': tags_mapping,
        'entity_nodes': entity_nodes,
        'entity_mapping': entity_mapping,
        'all_texts': all_texts,
        'all_labels': all_labels,
        'n_train': n_train,
        'n_test': n_test,
    }
    with open(os.path.join(output_dir, 'vocab_info.json'), 'w', encoding='utf-8') as f:
        json.dump(vocab_info, f, ensure_ascii=False)

    print('='*60)
    print('[完成] 所有数据已保存到', output_dir)
    print(f'  训练样本: {n_train}, 测试样本: {n_test}')
    print(f'  词汇: {len(word_nodes)}, POS: {len(tag_nodes)}, 实体: {len(entity_nodes)}')


if __name__ == '__main__':
    preprocess(
        train_csv_path=TRAIN_CSV,
        test_csv_path=TEST_CSV,
        output_dir=OUTPUT_DIR,
        word_emb_path=WORD_EMB_PATH,
        bert_model=BERT_MODEL,
        min_freq=MIN_FREQ,
        window_size=WINDOW_SIZE,
    )
