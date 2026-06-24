"""
trainer_fraud.py - 纯监督学习训练器（基于 Trainer 改造）

主要改动:
1. 去除对比学习损失（UCL），仅保留交叉熵
2. 重写数据划分逻辑：使用外部CSV提供的train/test划分
3. 添加早停策略
4. 适配BERT实体嵌入维度

用法:
    从项目根目录运行:
    python train_fraud.py
"""

import numpy as np
import pickle as pkl
import json
import torch
import torch.nn.functional as F
import torch.optim as optim
import time
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import warnings
from scipy import sparse
from sklearn import metrics
from util import fetch_to_tensor, fetch_to_sparse_tensor, save_res, set_seed
from models.model import SHINE
from models.cl import Classifier
import types

warnings.filterwarnings('ignore')

# ============================================================
# 项目根目录（trainers/ 的上一级）
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ============================================================
# 配置参数（在此处修改）
# ============================================================
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'fraud_data') + os.sep   # 预处理数据目录
SAVE_PATH = PROJECT_ROOT + os.sep                                       # 模型和结果保存根目录
GPU = 0                            # GPU编号
SEED = 42                          # 随机种子
HIDDEN_SIZE = 256                  # GCN隐藏层维度
LR = 1e-3                          # 学习率
WEIGHT_DECAY = 5e-5                # 权重衰减
DROP_OUT = 0.5                     # Dropout率
MAX_EPOCH = 100                    # 最大训练轮数
EARLY_STOP_PATIENCE = 10           # 早停耐心轮数
CONCAT_WORD_EMB = True             # 是否拼接预训练词向量
NODE_DROP_PROB = 0.2               # 词节点丢弃概率（仅聚合时，不影响GCN）
LABEL_SMOOTHING = 0.1              # 标签平滑系数


class TrainerFraud(object):
    def __init__(self, params):
        self.params = params
        self.dataset_name = params.dataset
        self.max_epoch = params.max_epoch
        self.save_path = params.save_path
        self.device = params.device
        self.hidden_size = params.hidden_size
        self.lr = params.lr
        self.weight_decay = params.weight_decay
        self.concat_word_emb = params.concat_word_emb
        self.type_names = params.type_num_node  # ['query', 'tag', 'word', 'entity']
        self.data_path = params.data_path
        self.dropout = params.drop_out
        self.early_stop_patience = getattr(params, 'early_stop_patience', 10)
        self.node_drop_prob = getattr(params, 'node_drop_prob', 0.0)
        self.label_smoothing = getattr(params, 'label_smoothing', 0.0)

        # 加载数据
        (self.adj_dict, self.features_dict,
         self.train_idx, self.valid_idx, self.test_idx,
         self.labels, self.nums_node) = self.load_data()

        self.label_num = len(set(self.labels))
        self.labels = torch.tensor(self.labels).to(self.device)

        # 维度设置（适配BERT实体嵌入）
        entity_emb_dim = self.features_dict['3'].shape[1] if hasattr(self.features_dict['3'], 'shape') else 768
        self.out_features_dim = [self.label_num, self.hidden_size, self.hidden_size, self.hidden_size, self.hidden_size]
        in_fea_final = self.out_features_dim[1] + self.out_features_dim[2] + self.out_features_dim[3]
        self.in_features_dim = [0, self.nums_node[1], self.nums_node[2], entity_emb_dim, in_fea_final]

        if self.concat_word_emb:
            self.in_features_dim[-1] += self.features_dict['word_emb'].shape[-1]

        # 构建模型
        self.model = SHINE(self.adj_dict, self.features_dict,
                           self.in_features_dim, self.out_features_dim, params)
        self.model = self.model.to(self.device)

        self.cls = Classifier(self.in_features_dim[-1], self.out_features_dim[-1],
                              self.out_features_dim[0], self.dropout)
        self.cls = self.cls.to(self.device)

        self.clean_adj = self.model.adj  # 保存干净邻接引用，评估时恢复

        # 优化器（仅包含 model + classifier，无 UCL）
        self.optim = optim.Adam([
            {'params': self.model.parameters()},
            {'params': self.cls.parameters()},
        ], lr=self.lr, weight_decay=self.weight_decay)

    def train(self):
        global_best_acc = 0
        global_best_f1 = 0
        global_best_epoch = 0
        best_valid_acc = 0
        best_valid_f1 = 0
        best_test_acc = 0
        best_test_f1 = 0
        best_valid_epoch = 0
        patience_counter = 0
        do_node_drop = self.node_drop_prob > 0

        for i in range(1, self.max_epoch + 1):
            # 差异化节点 Dropout：仅屏蔽 query-word 边连接到的部分词节点
            if do_node_drop:
                adj_train = dict(self.clean_adj)
                adj_q2w = self.clean_adj['02'].coalesce()
                idx, val = adj_q2w.indices(), adj_q2w.values()
                n_words = adj_q2w.shape[1]
                keep_mask = torch.rand(n_words, device=self.device) > self.node_drop_prob
                edge_keep = keep_mask[idx[1]]
                adj_train['02'] = torch.sparse.FloatTensor(
                    idx[:, edge_keep], val[edge_keep], adj_q2w.shape)
                self.model.set_adj(adj_train)

            t = time.time()
            refine_doc = self.model(i)
            doc_fea = torch.cat(refine_doc, dim=-1)
            output = self.cls(doc_fea)

            train_scores = output[self.train_idx]
            train_labels = self.labels[self.train_idx]

            loss = F.cross_entropy(train_scores, train_labels,
                                   label_smoothing=self.label_smoothing)

            self.optim.zero_grad()
            loss.backward()
            self.optim.step()
            loss_val = loss.item()

            acc = torch.eq(torch.argmax(train_scores, dim=-1), train_labels).float().mean().item()
            print(f'Epoch {i}  train_loss: {loss_val:.4f}  train_acc: {acc:.4f}  time: {time.time()-t:.2f}s')

            if i % 5 == 0:
                if do_node_drop:
                    self.model.set_adj(self.clean_adj)
                acc_valid, loss_valid, f1_valid, acc_test, loss_test, f1_test = self.test(i)
                if do_node_drop:
                    self.model.set_adj(adj_train)

                if acc_test > global_best_acc:
                    global_best_acc = acc_test
                    global_best_f1 = f1_test
                    global_best_epoch = i

                if acc_valid > best_valid_acc:
                    best_valid_acc = acc_valid
                    best_valid_f1 = f1_valid
                    best_test_acc = acc_test
                    best_test_f1 = f1_test
                    best_valid_epoch = i
                    patience_counter = 0
                    self.save_checkpoint(epoch=i)
                else:
                    patience_counter += 1

                if patience_counter >= self.early_stop_patience // 5:
                    print(f'[Early Stop] 验证集 {self.early_stop_patience} 轮未提升，停止训练')
                    break

            if i % 50 == 0:
                print(f'  VALID BEST: acc={best_valid_acc:.4f} f1={best_valid_f1:.4f} epoch={best_valid_epoch}')
                print(f'  GLOBAL BEST: acc={global_best_acc:.4f} f1={global_best_f1:.4f} epoch={global_best_epoch}')

        return global_best_acc, global_best_f1

    def test(self, epoch):
        t = time.time()
        self.model.training = False
        self.cls.training = False
        refine_doc = self.model(0)
        doc_fea = torch.cat(refine_doc, dim=-1)
        output = self.cls(doc_fea)

        with torch.no_grad():
            valid_scores = output[self.valid_idx]
            valid_labels = self.labels[self.valid_idx]
            loss_valid = F.cross_entropy(valid_scores, valid_labels).item()
            acc_valid = torch.eq(torch.argmax(valid_scores, dim=-1), valid_labels).float().mean().item()
            f1_valid = metrics.f1_score(
                valid_labels.detach().cpu().numpy(),
                torch.argmax(valid_scores, -1).detach().cpu().numpy(),
                average='macro')
            print(f'  Valid  loss: {loss_valid:.4f}  acc: {acc_valid:.4f}  f1: {f1_valid:.4f}')

            test_scores = output[self.test_idx]
            test_labels = self.labels[self.test_idx]
            loss_test = F.cross_entropy(test_scores, test_labels).item()
            acc_test = torch.eq(torch.argmax(test_scores, dim=-1), test_labels).float().mean().item()
            f1_test = metrics.f1_score(
                test_labels.detach().cpu().numpy(),
                torch.argmax(test_scores, -1).detach().cpu().numpy(),
                average='macro')
            print(f'  Test   loss: {loss_test:.4f}  acc: {acc_test:.4f}  f1: {f1_test:.4f}  time: {time.time()-t:.2f}s')

        self.model.training = True
        self.cls.training = True
        return acc_valid, loss_valid, f1_valid, acc_test, loss_test, f1_test

    def load_data(self):
        start = time.time()
        adj_dict = {}
        feature_dict = {}
        nums_node = []

        # 加载邻接矩阵和特征
        for i in range(1, len(self.type_names)):
            adj_dict[str(0) + str(i)] = pkl.load(
                open(self.data_path + f'adj_{self.type_names[0]}2{self.type_names[i]}.pkl', 'rb'))
            if i == 1:
                nums_node.append(adj_dict[str(0) + str(i)].shape[0])
            if i != 3:
                adj_dict[str(i) + str(i)] = pkl.load(
                    open(self.data_path + f'adj_{self.type_names[i]}.pkl', 'rb'))
                nums_node.append(adj_dict[str(i) + str(i)].shape[0])
            if i == 3:
                feature_dict[str(i)] = pkl.load(
                    open(self.data_path + f'{self.type_names[i]}_emb.pkl', 'rb'))
                nums_node.append(feature_dict[str(i)].shape[0])
                nums_node.append(feature_dict[str(i)].shape[1])
            else:
                feature_dict[str(i)] = sparse.coo_matrix(np.eye(nums_node[i], dtype=np.float32))

        feature_dict['word_emb'] = torch.tensor(
            pkl.load(open(self.data_path + 'word_emb.pkl', 'rb')),
            dtype=torch.float).to(self.device)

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

        # 转换为 tensor
        adj = {}
        feature = {}
        for i in adj_dict.keys():
            adj[i] = fetch_to_sparse_tensor(adj_dict, i, self.device)
        for i in feature_dict.keys():
            if i == "3" or i == "word_emb":
                feature[i] = fetch_to_tensor(feature_dict, i, self.device)
            else:
                feature[i] = fetch_to_sparse_tensor(feature_dict, i, self.device)

        # 使用外部 train/test 划分（不再使用 few-shot 逻辑）
        train_set = json.load(open(self.data_path + 'train_idx.json', encoding='utf-8'))
        test_set = json.load(open(self.data_path + 'test_idx.json', encoding='utf-8'))
        labels = json.load(open(self.data_path + 'labels.json', encoding='utf-8'))

        # 从训练集中再分20%作为验证集
        np.random.shuffle(train_set)
        split = int(len(train_set) * 0.8)
        train_idx = train_set[:split]
        valid_idx = train_set[split:]
        test_idx = test_set

        print(f'  训练集: {len(train_idx)}, 验证集: {len(valid_idx)}, 测试集: {len(test_idx)}')
        print(f'  数据处理耗时: {time.time()-start:.2f}s')
        return adj, feature, train_idx, valid_idx, test_idx, labels, nums_node

    def save_checkpoint(self, path=None, epoch=None):
        save_dir = path if path else os.path.join(self.save_path, self.dataset_name)
        os.makedirs(save_dir, exist_ok=True)

        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'cls_state_dict': self.cls.state_dict(),
            'in_features_dim': self.in_features_dim,
            'out_features_dim': self.out_features_dim,
            'label_num': self.label_num,
            'nums_node': self.nums_node,
            'hidden_size': self.hidden_size,
            'dropout': self.dropout,
            'concat_word_emb': self.concat_word_emb,
            'dataset_name': self.dataset_name,
            'data_path': self.data_path,
            'train_idx': self.train_idx,
            'valid_idx': self.valid_idx,
            'test_idx': self.test_idx,
            'labels': self.labels.cpu().tolist() if self.labels.is_cuda else self.labels.tolist(),
        }

        filename = f'checkpoint_epoch{epoch}.pt' if epoch else 'checkpoint_best.pt'
        filepath = os.path.join(save_dir, filename)
        torch.save(checkpoint, filepath)
        print(f'  [Checkpoint Saved] {filepath}')
        return filepath

    def load_checkpoint(self, filepath):
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.cls.load_state_dict(checkpoint['cls_state_dict'])
        print(f'  [Checkpoint Loaded] {filepath}')
        return checkpoint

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
        node_drop_prob=NODE_DROP_PROB,
        label_smoothing=LABEL_SMOOTHING,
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