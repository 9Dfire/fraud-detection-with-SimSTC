"""
inference.py - 入口脚本：SimSTC 模型推理

用法:
    python inference.py --dataset snippets --ckpt ./snippets/checkpoint_best.pt
    python inference.py --dataset snippets --ckpt ./snippets/checkpoint_best.pt --gpu 0
    python inference.py --dataset snippets --ckpt ./snippets/checkpoint_best.pt --verbose

实际推理逻辑在 evaluation/inference.py
"""
import os
import sys
# 确保项目根目录在 sys.path 中
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.inference import main

if __name__ == '__main__':
    main()
