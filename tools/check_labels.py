import json
import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding='utf-8')

# 加载标签映射
labels = json.load(open(os.path.join(PROJECT_ROOT, 'data/snippets_data/labels.json')))
unique_labels = sorted(set(labels))
print(f"Unique labels: {unique_labels}")
print(f"Number of classes: {len(unique_labels)}")

# 加载原始数据看标签名
data = json.load(open(os.path.join(PROJECT_ROOT, 'original_datasets/Snippets/snippets_split.json'), encoding='utf-8'))
samples = list(data['train'].values())[:10]
print("\nSample data:")
for s in samples:
    print(f"  label={s.get('label')}, text={s.get('text', '')[:50]}")
