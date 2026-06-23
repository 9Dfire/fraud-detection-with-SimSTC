"""
train_fraud.py - 入口脚本：训练诈骗检测模型

用法:
    python train_fraud.py

配置参数在 trainers/trainer_fraud.py 顶部修改。
"""
import os
import sys
# 确保项目根目录在 sys.path 中
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from trainers.trainer_fraud import (
    TrainerFraud, DATA_DIR, SAVE_PATH, GPU, SEED,
    HIDDEN_SIZE, LR, WEIGHT_DECAY, DROP_OUT, MAX_EPOCH,
    EARLY_STOP_PATIENCE, CONCAT_WORD_EMB
)
from utils import save_res, set_seed
import torch
import types
import warnings

warnings.filterwarnings('ignore')

if __name__ == '__main__':
    params = types.SimpleNamespace(
        dataset='fraud',
        data_path=DATA_DIR,
        save_path=SAVE_PATH,
        device=torch.device(f'cuda:{GPU}' if torch.cuda.is_available() else 'cpu'),
        seed=SEED,
        hidden_size=HIDDEN_SIZE,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        drop_out=DROP_OUT,
        max_epoch=MAX_EPOCH,
        early_stop_patience=EARLY_STOP_PATIENCE,
        concat_word_emb=CONCAT_WORD_EMB,
        type_num_node=['query', 'tag', 'word', 'entity'],
        save_name=os.path.join(SAVE_PATH, 'result_torch_fraud.json'),
        # 兼容属性（原Trainer引用但本实验不使用）
        ucl_temp=0.5, alpha=0, theta=1.0,
        whether_warmup=False, warmup_epochs=10, cos=True, schedule=[120, 160],
    )

    print(f'Device: {params.device}')
    print(f'Max Epoch: {params.max_epoch}, LR: {params.lr}, Early Stop: {params.early_stop_patience}')

    set_seed(params.seed)
    trainer = TrainerFraud(params)
    test_acc, best_f1 = trainer.train()

    final_ckpt = trainer.save_checkpoint(epoch=params.max_epoch)
    print(f'[Final Checkpoint] {final_ckpt}')

    save_res(params, test_acc, best_f1)
    del trainer
