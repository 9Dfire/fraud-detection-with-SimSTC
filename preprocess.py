"""
preprocess.py - 入口脚本：英文数据集预处理

用法:
    python preprocess.py --dataset_name snippets --aug_type context
    python preprocess.py --dataset_name mr --aug_type wordnet

实际处理逻辑在 preprocessing/preprocess.py
"""
import os
import sys
# 确保项目根目录在 sys.path 中
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from preprocessing.preprocess import *

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_name', required=True, default="snippets", type=str)
    parser.add_argument('--aug_type', default="context", type=str)
    args = parser.parse_args()
    dataset_name = args.dataset_name.strip()
    aug_type = args.aug_type.strip()

    if dataset_name in ['mr', 'snippets', 'TagMyNews', 'ohsumed']:
        remove_StopWord = True
    else:
        remove_StopWord = False
    ori_file = './{}_split.json'.format(dataset_name)
    text_aug(ori_file, dataset_name, aug_type)
    make_node2id_eng_text(dataset_name, aug_type, remove_StopWord)
