"""
predict_text.py - 对新文本进行分类预测

用法:
    python predict_text.py --text "your text here"
    python predict_text.py --interactive

方案说明:
    由于 SimSTC 是 Transductive 模型，新文本需要加入图中重新训练。
    本脚本提供两种方案:
    
    1. 相似度匹配 (默认): 找到与新文本最相似的训练样本，返回其标签
    2. 关键词匹配: 基于关键词快速判断类别

    如需精确预测，请将新文本加入 original_datasets/ 目录，重新运行:
        python preprocess.py --dataset_name snippets --aug_type context
        python train.py --dataset snippets
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pickle as pkl
import json
import re
from collections import Counter


def clean_str(string):
    """文本清洗"""
    string = re.sub(r"[^A-Za-z0-9(),!?\'\`]", " ", string)
    string = re.sub(r"\'s", " \'s", string)
    string = re.sub(r"\'ve", " \'ve", string)
    string = re.sub(r"n\'t", " n\'t", string)
    string = re.sub(r"\'re", " \'re", string)
    string = re.sub(r"\'d", " \'d", string)
    string = re.sub(r"\'ll", " \'ll", string)
    string = re.sub(r",", " , ", string)
    string = re.sub(r"!", " ! ", string)
    string = re.sub(r"\(", " \( ", string)
    string = re.sub(r"\)", " \) ", string)
    string = re.sub(r"\?", " \? ", string)
    string = re.sub(r"\s{2,}", " ", string)
    return string.strip().lower()


def load_dataset(dataset_name):
    """加载原始数据集"""
    base_path = f'./original_datasets/{dataset_name}/'
    
    # 尝试不同的文件名
    for fname in [f'{dataset_name.lower()}_split.json', f'{dataset_name}_split.json']:
        try:
            data = json.load(open(base_path + fname, 'r', encoding='utf-8'))
            return data
        except FileNotFoundError:
            continue
    
    return None


def get_train_samples(dataset, dataset_name):
    """获取训练样本"""
    samples = []
    
    if 'train' in dataset:
        for idx, item in dataset['train'].items():
            if isinstance(item, dict):
                text = item.get('text', '')
                label = item.get('label', None)
            else:
                text = item
                label = None
            samples.append({'text': text, 'label': label})
    
    return samples


def word_overlap_similarity(text1, text2):
    """基于词重叠的相似度"""
    words1 = set(clean_str(text1).split())
    words2 = set(clean_str(text2).split())
    
    if not words1 or not words2:
        return 0.0
    
    intersection = words1 & words2
    union = words1 | words2
    
    return len(intersection) / len(union) if union else 0.0


def predict_by_similarity(text, train_samples, top_k=5):
    """基于相似度预测"""
    similarities = []
    
    for sample in train_samples:
        sim = word_overlap_similarity(text, sample['text'])
        similarities.append((sim, sample['label'], sample['text'][:50]))
    
    # 排序
    similarities.sort(reverse=True, key=lambda x: x[0])
    
    # 取 top-k 投票
    top_k_samples = similarities[:top_k]
    labels = [s[1] for s in top_k_samples if s[0] > 0]
    
    if not labels:
        return None, 0.0, []
    
    # 多数投票
    label_counts = Counter(labels)
    pred_label = label_counts.most_common(1)[0][0]
    confidence = label_counts[pred_label] / len(labels)
    
    return pred_label, confidence, top_k_samples


def predict_by_keywords(text, label_keywords):
    """基于关键词预测"""
    text_lower = text.lower()
    
    scores = {}
    for label, keywords in label_keywords.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        scores[label] = score
    
    if not any(scores.values()):
        return None, 0.0
    
    pred_label = max(scores, key=scores.get)
    total = sum(scores.values())
    confidence = scores[pred_label] / total if total > 0 else 0.0
    
    return pred_label, confidence


def get_snippets_keywords():
    """Snippets 数据集的关键词"""
    return {
        0: ['library', 'book', 'read', 'author', 'novel', 'literature'],
        1: ['sport', 'game', 'team', 'player', 'football', 'basketball', 'win'],
        2: ['business', 'company', 'market', 'stock', 'finance', 'economy'],
        3: ['technology', 'software', 'computer', 'internet', 'web', 'digital'],
        4: ['science', 'research', 'study', 'experiment', 'discovery'],
        5: ['health', 'medical', 'doctor', 'hospital', 'treatment', 'disease'],
        6: ['politics', 'government', 'election', 'president', 'law'],
        7: ['entertainment', 'movie', 'music', 'actor', 'film', 'celebrity'],
        8: ['education', 'school', 'student', 'teacher', 'university', 'learn'],
    }


def interactive_mode(train_samples, label_keywords):
    """交互模式"""
    print("\n" + "=" * 60)
    print("SimSTC 文本分类预测 (交互模式)")
    print("=" * 60)
    print("输入文本进行分类，输入 'quit' 退出")
    print("=" * 60 + "\n")
    
    while True:
        try:
            text = input("请输入文本: ").strip()
        except EOFError:
            break
        
        if not text or text.lower() == 'quit':
            print("再见!")
            break
        
        # 相似度预测
        pred_sim, conf_sim, top_samples = predict_by_similarity(text, train_samples)
        
        # 关键词预测
        pred_kw, conf_kw = predict_by_keywords(text, label_keywords)
        
        print("\n--- 预测结果 ---")
        
        if pred_sim is not None:
            print(f"[相似度匹配] 类别: {pred_sim}, 置信度: {conf_sim:.2%}")
            print(f"  匹配样本: {top_samples[0][2]}... (相似度: {top_samples[0][0]:.2f})")
        
        if pred_kw is not None:
            print(f"[关键词匹配] 类别: {pred_kw}, 置信度: {conf_kw:.2%}")
        
        # 综合判断
        if pred_sim is not None and pred_kw is not None:
            if pred_sim == pred_kw:
                print(f"\n>>> 最终预测: 类别 {pred_sim} (两种方法一致)")
            else:
                print(f"\n>>> 建议: 类别 {pred_sim} (相似度) 或 {pred_kw} (关键词)")
        elif pred_sim is not None:
            print(f"\n>>> 最终预测: 类别 {pred_sim}")
        elif pred_kw is not None:
            print(f"\n>>> 最终预测: 类别 {pred_kw}")
        else:
            print("\n>>> 无法预测，请尝试更长的文本")
        
        print()


def main():
    parser = argparse.ArgumentParser(description='Text Classification Prediction')
    parser.add_argument('--text', type=str, help='Text to classify')
    parser.add_argument('--file', type=str, help='File containing texts')
    parser.add_argument('--dataset', type=str, default='Snippets')
    parser.add_argument('--interactive', '-i', action='store_true', help='Interactive mode')
    parser.add_argument('--top_k', type=int, default=5, help='Top-k similar samples')
    args = parser.parse_args()
    
    # 加载数据集
    print(f"[Loading Dataset] {args.dataset}")
    dataset = load_dataset(args.dataset)
    
    if dataset is None:
        print(f"[Error] Dataset not found: {args.dataset}")
        print("Available datasets: Snippets, MR, Twitter, StackOverflow")
        return
    
    # 获取训练样本
    train_samples = get_train_samples(dataset, args.dataset)
    print(f"[Loaded] {len(train_samples)} training samples")
    
    # 获取关键词
    label_keywords = get_snippets_keywords() if args.dataset.lower() == 'snippets' else {}
    
    # 交互模式
    if args.interactive:
        interactive_mode(train_samples, label_keywords)
        return
    
    # 单次预测
    if args.text:
        texts = [args.text]
    elif args.file:
        with open(args.file, 'r', encoding='utf-8') as f:
            texts = [line.strip() for line in f if line.strip()]
    else:
        print("Error: Please provide --text, --file, or use --interactive")
        return
    
    print("\n[Predictions]")
    for i, text in enumerate(texts):
        pred_sim, conf_sim, top_samples = predict_by_similarity(text, train_samples, args.top_k)
        pred_kw, conf_kw = predict_by_keywords(text, label_keywords)
        
        print(f"\n[{i+1}] {text[:60]}{'...' if len(text) > 60 else ''}")
        
        if pred_sim is not None:
            print(f"    相似度匹配: 类别 {pred_sim} ({conf_sim:.2%})")
        if pred_kw is not None:
            print(f"    关键词匹配: 类别 {pred_kw} ({conf_kw:.2%})")


if __name__ == '__main__':
    main()
