"""
evaluate_robustness.py - 扰动集推理与鲁棒性评估

核心方案: 冻结PMI邻接矩阵 + 重算Query关联（TF-IDF）+ 冻结模型前向传播

用法:
    # 仅获取基线
    python evaluate_robustness.py --ckpt ./fraud/checkpoint_best.pt --baseline_only

    # 评估所有扰动策略
    python evaluate_robustness.py --ckpt ./fraud/checkpoint_best.pt --perturbed_dir ./perturbed_data/
"""

import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import types
import re
import numpy as np
import pickle as pkl
import torch
import torch.nn.functional as F
from scipy import sparse
from scipy.sparse import coo_matrix
from sklearn import metrics
from sklearn.feature_extraction.text import TfidfVectorizer

from models.model import SHINE
from models.cl import Classifier
from utils import fetch_to_tensor, fetch_to_sparse_tensor

import jieba
import jieba.posseg as pseg


# ============================================================
# POS粗粒度映射（与preprocess_fraud.py一致）
# ============================================================
POS_COARSE_MAP = {
    'n': 'n', 'nr': 'n', 'ns': 'n', 'nt': 'n', 'nz': 'n', 'ng': 'n',
    'v': 'v', 'vd': 'v', 'vn': 'v', 'vg': 'v',
    'a': 'a', 'ad': 'a', 'an': 'a', 'ag': 'a',
    'r': 'r', 'd': 'd', 'p': 'p', 'c': 'c', 'm': 'm', 'q': 'q',
    'f': 'f', 't': 't', 'u': 'u', 'y': 'y', 'e': 'e', 'o': 'o',
    'w': 'w', 'x': 'x', 'eng': 'eng',
    'PER': 'PER', 'LOC': 'LOC', 'ORG': 'ORG',
}


def coarse_pos(tag):
    return POS_COARSE_MAP.get(tag, 'x')


# ============================================================
# 模型加载
# ============================================================
def load_model_from_checkpoint(ckpt_path, data_path, device, type_names=None):
    """从checkpoint加载完整模型"""
    if type_names is None:
        type_names = ['query', 'tag', 'word', 'entity']

    ckpt = torch.load(ckpt_path, map_location=device)

    # 加载图数据
    adj_dict, feature_dict, nums_node = _build_adj_and_features(data_path, type_names, device)

    # 构建params
    params = types.SimpleNamespace(
        device=device,
        drop_out=ckpt['dropout'],
        concat_word_emb=ckpt['concat_word_emb'],
        type_num_node=type_names,
    )

    # 重建模型
    model = SHINE(adj_dict, feature_dict,
                  ckpt['in_features_dim'], ckpt['out_features_dim'], params)
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)
    model.eval()

    # 重建分类器
    cls = Classifier(
        ckpt['in_features_dim'][-1],
        ckpt['out_features_dim'][-1],
        ckpt['out_features_dim'][0],
        ckpt['dropout'])
    cls.load_state_dict(ckpt['cls_state_dict'])
    cls = cls.to(device)
    cls.eval()

    return model, cls, adj_dict, feature_dict, ckpt


def _build_adj_and_features(data_path, type_names, device):
    """构建邻接矩阵和特征矩阵"""
    adj_dict = {}
    feature_dict = {}
    nums_node = []

    for i in range(1, len(type_names)):
        adj_dict[str(0) + str(i)] = pkl.load(
            open(data_path + f'adj_{type_names[0]}2{type_names[i]}.pkl', 'rb'))
        if i == 1:
            nums_node.append(adj_dict[str(0) + str(i)].shape[0])
        if i != 3:
            adj_dict[str(i) + str(i)] = pkl.load(
                open(data_path + f'adj_{type_names[i]}.pkl', 'rb'))
            nums_node.append(adj_dict[str(i) + str(i)].shape[0])
        if i == 3:
            feature_dict[str(i)] = pkl.load(
                open(data_path + f'{type_names[i]}_emb.pkl', 'rb'))
            nums_node.append(feature_dict[str(i)].shape[0])
            nums_node.append(feature_dict[str(i)].shape[1])
        else:
            feature_dict[str(i)] = sparse.coo_matrix(np.eye(nums_node[i], dtype=np.float32))

    feature_dict['word_emb'] = torch.tensor(
        pkl.load(open(data_path + 'word_emb.pkl', 'rb')),
        dtype=torch.float).to(device)

    ent_emb = feature_dict['3']
    ent_emb_normed = ent_emb / np.sqrt(np.square(ent_emb).sum(-1, keepdims=True) + 1e-9)
    adj_dict['01'] = sparse.coo_matrix(adj_dict['01'], dtype=np.float32)
    adj_dict['11'] = sparse.coo_matrix(adj_dict['11'], dtype=np.float32)
    adj_33_cpu = np.matmul(ent_emb_normed, ent_emb_normed.transpose())
    adj_33_cpu = adj_33_cpu * np.float32(adj_33_cpu > 0)
    adj_dict['33'] = sparse.coo_matrix(adj_33_cpu, dtype=np.float32)
    adj_dict['22'] = adj_dict['22'].astype(np.float32)
    adj_dict['02'] = adj_dict['02'].astype(np.float32)
    adj_dict['03'] = adj_dict['03'].astype(np.float32)

    adj = {}
    feature = {}
    for k in adj_dict.keys():
        adj[k] = fetch_to_sparse_tensor(adj_dict, k, device)
    for k in feature_dict.keys():
        if k in ("3", "word_emb"):
            feature[k] = fetch_to_tensor(feature_dict, k, device)
        else:
            feature[k] = fetch_to_sparse_tensor(feature_dict, k, device)

    return adj, feature, nums_node


# ============================================================
# 扰动文本重算Query关联
# ============================================================
def tokenize_text(text):
    """分词+POS标注"""
    words, tags = [], []
    for w, t in pseg.cut(text):
        w = w.strip()
        if w:
            words.append(w)
            tags.append(coarse_pos(t))
    return words, tags


def recompute_query_adj(perturbed_texts, test_idx, n_total, vocab_info, device):
    """
    对扰动文本重新计算Query关联矩阵（仅更新test_idx行）。

    返回: 更新后的 adj dict（包含新的 '01', '02', '03'）
    """
    words_mapping = vocab_info['words_mapping']
    tags_mapping = vocab_info['tags_mapping']
    entity_mapping = vocab_info['entity_mapping']

    n_words = len(words_mapping)
    n_tags = len(tags_mapping)
    n_entities = len(entity_mapping)

    # 加载原始query关联矩阵
    data_path = vocab_info.get('data_path', './data/fraud_data/')
    orig_q2w = pkl.load(open(os.path.join(data_path, 'adj_query2word.pkl'), 'rb'))
    orig_q2t = pkl.load(open(os.path.join(data_path, 'adj_query2tag.pkl'), 'rb'))
    orig_q2e = pkl.load(open(os.path.join(data_path, 'adj_query2entity.pkl'), 'rb'))

    # 转换为lil_matrix以便高效修改行
    q2w = orig_q2w.tolil()
    q2t = orig_q2t.tolil() if sparse.issparse(orig_q2t) else sparse.lil_matrix(orig_q2t)
    q2e = orig_q2e.tolil()

    # 对每条扰动文本重算TF-IDF
    test_idx_set = set(test_idx)
    for item in perturbed_texts:
        idx = item['idx']
        global_idx = vocab_info['n_train'] + idx  # 全局索引
        if global_idx not in test_idx_set:
            continue

        text = item['text']
        words, tags = tokenize_text(text)

        # 重算 query-word TF-IDF（简化：使用词频归一化）
        word_counts = {}
        for w in words:
            if w in words_mapping:
                word_counts[words_mapping[w]] = word_counts.get(words_mapping[w], 0) + 1
        total_words = max(len(words), 1)
        q2w_row = np.zeros(n_words)
        for widx, cnt in word_counts.items():
            q2w_row[widx] = cnt / total_words  # 简化TF
        q2w[global_idx] = q2w_row

        # 重算 query-tag TF-IDF
        tag_counts = {}
        for t in tags:
            if t in tags_mapping:
                tag_counts[tags_mapping[t]] = tag_counts.get(tags_mapping[t], 0) + 1
        total_tags = max(len(tags), 1)
        q2t_row = np.zeros(n_tags)
        for tidx, cnt in tag_counts.items():
            q2t_row[tidx] = cnt / total_tags
        q2t[global_idx] = q2t_row

        # 重算 query-entity
        from preprocessing.preprocess_fraud import extract_entities
        entities = extract_entities(text)
        q2e_row = np.zeros(n_entities)
        for e in set(entities):
            if e in entity_mapping:
                q2e_row[entity_mapping[e]] = 1
        q2e[global_idx] = q2e_row

    # 转回COO稀疏矩阵
    q2w_coo = q2w.tocsr().tocoo().astype(np.float32)
    q2t_coo = q2t.tocsr().tocoo().astype(np.float32)
    q2e_coo = q2e.tocsr().tocoo().astype(np.float32)

    return q2w_coo, q2t_coo, q2e_coo


def compute_vocab_coverage(perturbed_texts, words_mapping):
    """计算扰动文本的词汇覆盖率"""
    total_tokens = 0
    covered_tokens = 0
    for item in perturbed_texts:
        words, _ = tokenize_text(item['text'])
        total_tokens += len(words)
        covered_tokens += sum(1 for w in words if w in words_mapping)
    return covered_tokens / max(total_tokens, 1)


# ============================================================
# 评估指标
# ============================================================
def compute_all_metrics(preds, labels, base_preds=None):
    """计算完整评估指标"""
    acc = (preds == labels).mean()
    f1_macro = metrics.f1_score(labels, preds, average='macro')

    result = {
        'acc': float(acc),
        'f1_macro': float(f1_macro),
        'confusion_matrix': metrics.confusion_matrix(labels, preds).tolist(),
    }

    if base_preds is not None:
        base_acc = (base_preds == labels).mean()
        # PD: 性能衰减率
        result['pd_acc'] = float((base_acc - acc) / max(base_acc, 1e-9) * 100)
        result['pd_f1'] = float(0)  # 需要base_f1，在外层计算

        # LFR: 标签翻转率（原正确->现错误）
        correct_before = (base_preds == labels)
        flipped = correct_before & (preds != labels)
        result['lfr'] = float(flipped.sum() / max(correct_before.sum(), 1))

    return result


# ============================================================
# 主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='扰动鲁棒性评估')
    parser.add_argument('--ckpt', type=str, required=True, help='Checkpoint路径')
    parser.add_argument('--data_path', type=str, default='./data/fraud_data/', help='数据目录')
    parser.add_argument('--perturbed_dir', type=str, default=None, help='扰动数据目录')
    parser.add_argument('--baseline_only', action='store_true', help='仅计算基线')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--output', type=str, default='./robustness_results.json', help='结果输出')
    parser.add_argument('--strategies', nargs='+', default=['C', 'U', 'E', 'CU', 'CUE'])
    args = parser.parse_args()

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # 加载模型
    print('[Loading Model]')
    model, cls, adj, feature_dict, ckpt = load_model_from_checkpoint(
        args.ckpt, args.data_path, device)

    test_idx = ckpt['test_idx']
    labels = np.array(ckpt['labels'])
    test_labels = labels[test_idx]

    # 加载词汇信息
    vocab_info = json.load(open(os.path.join(args.data_path, 'vocab_info.json'), 'r'))
    vocab_info['data_path'] = args.data_path

    # === 基线评估 ===
    print('\n[Baseline Evaluation]')
    with torch.no_grad():
        refine_doc = model(0)
        doc_fea = torch.cat(refine_doc, dim=-1)
        output = cls(doc_fea)
        all_preds = torch.argmax(output, dim=-1).cpu().numpy()

    base_preds_test = all_preds[test_idx]
    base_acc = (base_preds_test == test_labels).mean()
    base_f1 = metrics.f1_score(test_labels, base_preds_test, average='macro')
    print(f'  Baseline Acc: {base_acc:.4f}')
    print(f'  Baseline F1:  {base_f1:.4f}')

    results = {
        'baseline': {
            'acc': float(base_acc),
            'f1_macro': float(base_f1),
            'confusion_matrix': metrics.confusion_matrix(test_labels, base_preds_test).tolist(),
        }
    }

    if args.baseline_only:
        json.dump(results, open(args.output, 'w'), indent=2)
        print(f'\n结果已保存到 {args.output}')
        return

    # === 扰动评估 ===
    if not args.perturbed_dir:
        print('警告: 未指定 --perturbed_dir，仅输出基线结果')
        json.dump(results, open(args.output, 'w'), indent=2)
        return

    all_results = {'baseline': results['baseline']}

    for strategy in args.strategies:
        pert_path = os.path.join(args.perturbed_dir, f'test_{strategy}.json')
        if not os.path.exists(pert_path):
            print(f'\n[跳过] {pert_path} 不存在')
            continue

        print(f'\n[Strategy: {strategy}]')
        perturbed_texts = json.load(open(pert_path, 'r', encoding='utf-8'))

        # 词汇覆盖率
        coverage = compute_vocab_coverage(perturbed_texts, vocab_info['words_mapping'])
        print(f'  词汇覆盖率: {coverage:.2%}')

        # 重算Query关联
        q2w_new, q2t_new, q2e_new = recompute_query_adj(
            perturbed_texts, test_idx, len(labels), vocab_info, device)

        # 构建扰动后的adj dict
        adj_pert = dict(adj)  # 浅拷贝（PMI矩阵不变）
        adj_pert['02'] = fetch_to_sparse_tensor(
            {'02': q2w_new}, '02', device)
        adj_pert['01'] = fetch_to_sparse_tensor(
            {'01': q2t_new}, '01', device)
        adj_pert['03'] = fetch_to_sparse_tensor(
            {'03': q2e_new}, '03', device)

        # 冻结模型前向传播
        model.eval()
        cls.eval()
        with torch.no_grad():
            refine_doc_pert = model.forward_with_adj(adj_pert)
            doc_fea_pert = torch.cat(refine_doc_pert, dim=-1)
            output_pert = cls(doc_fea_pert)
            pert_preds = torch.argmax(output_pert, dim=-1).cpu().numpy()

        pert_preds_test = pert_preds[test_idx]

        # 计算指标
        pert_metrics = compute_all_metrics(pert_preds_test, test_labels, base_preds_test)
        # 补充F1的PD
        pert_f1 = metrics.f1_score(test_labels, pert_preds_test, average='macro')
        pert_metrics['pd_f1'] = float((base_f1 - pert_f1) / max(base_f1, 1e-9) * 100)
        pert_metrics['vocab_coverage'] = float(coverage)

        print(f'  Acc: {pert_metrics["acc"]:.4f}  (PD: {pert_metrics["pd_acc"]:.1f}%)')
        print(f'  F1:  {pert_f1:.4f}  (PD: {pert_metrics["pd_f1"]:.1f}%)')
        print(f'  LFR: {pert_metrics["lfr"]:.2%}')

        all_results[strategy] = pert_metrics

    # 保存结果
    json.dump(all_results, open(args.output, 'w'), indent=2)
    print(f'\n{"="*60}')
    print(f'[完成] 所有结果已保存到 {args.output}')

    # 打印汇总表格
    print(f'\n{"="*60}')
    print('汇总表格:')
    print(f'{"Strategy":<10} {"Acc":>8} {"F1":>8} {"PD_Acc":>8} {"PD_F1":>8} {"LFR":>8} {"Coverage":>10}')
    print('-' * 60)
    base = all_results['baseline']
    print(f'{"Baseline":<10} {base["acc"]:>8.4f} {base["f1_macro"]:>8.4f} {"---":>8} {"---":>8} {"---":>8} {"---":>10}')
    for s in args.strategies:
        if s in all_results:
            r = all_results[s]
            print(f'{s:<10} {r["acc"]:>8.4f} {r.get("f1_macro", 0):>8.4f} '
                  f'{r["pd_acc"]:>7.1f}% {r["pd_f1"]:>7.1f}% '
                  f'{r["lfr"]:>7.1%} {r["vocab_coverage"]:>9.1%}')


if __name__ == '__main__':
    main()
