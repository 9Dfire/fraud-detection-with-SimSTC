"""
preprocess_fraud.py - 入口脚本：中文诈骗对话数据预处理

用法:
    python preprocess_fraud.py

配置参数在 preprocessing/preprocess_fraud.py 顶部修改。
"""
import os
import sys
# 确保项目根目录在 sys.path 中
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from preprocessing.preprocess_fraud import (
    preprocess, TRAIN_CSV, TEST_CSV, OUTPUT_DIR, WORD_EMB_PATH,
    BERT_MODEL, MIN_FREQ, WINDOW_SIZE
)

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
