"""
inference.py - SimSTC 模型推理脚本

用法:
    # 对测试集做预测
    python inference.py --dataset snippets --ckpt ./snippets/checkpoint_best.pt
    
    # 指定 GPU
    python inference.py --dataset snippets --ckpt ./snippets/checkpoint_best.pt --gpu 0
    
    # 输出详细预测结果
    python inference.py --dataset snippets --ckpt ./snippets/checkpoint_best.pt --verbose

注意:
    此模型是 Transductive（直推式）的，推理时使用训练时构建的图。
    如需对新文本做预测，需要将新文本加入图中重新预处理。
"""

from __future__ import division
from __future__ import print_function
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import numpy as np
import pickle as pkl
import json
import torch
import torch.nn.functional as F
import time
from scipy import sparse
from sklearn import metrics

from models.model import SHINE
from models.cl import Classifier
from utils import fetch_to_tensor, fetch_to_sparse_tensor


def load_checkpoint(ckpt_path, device):
    """加载 checkpoint"""
    print(f'[Loading Checkpoint] {ckpt_path}')
    checkpoint = torch.load(ckpt_path, map_location=device)
    return checkpoint


def build_adj_and_features(data_path, type_names, device):
    """
    从预处理数据构建邻接矩阵和特征矩阵。
    与 Trainer.load_data() 逻辑一致，但只返回图数据。
    """
    start = time.time()
    adj_dict = {}
    feature_dict = {}
    nums_node = []
    
    for i in range(1, len(type_names)):
        adj_dict[str(0) + str(i)] = pkl.load(
            open(data_path + './adj_{}2{}.pkl'.format(type_names[0], type_names[i]), 'rb'))
        if i == 1:
            nums_node.append(adj_dict[str(0) + str(i)].shape[0])
        if i != 3:
            adj_dict[str(i) + str(i)] = pkl.load(
                open(data_path + './adj_{}.pkl'.format(type_names[i]), 'rb'))
            nums_node.append(adj_dict[str(i) + str(i)].shape[0])
        if i == 3:
            feature_dict[str(i)] = pkl.load(
                open(data_path + './{}_emb.pkl'.format(type_names[i]), 'rb'))
            nums_node.append(feature_dict[str(i)].shape[0])
            nums_node.append(feature_dict[str(i)].shape[1])
        else:
            feature_dict[str(i)] = sparse.coo_matrix(np.eye(nums_node[i], dtype=np.float32))

    feature_dict['word_emb'] = torch.tensor(pkl.load(
        open(data_path + './word_emb.pkl', 'rb')), dtype=torch.float).to(device)
    
    ent_emb = feature_dict['3']
    ent_emb_normed = ent_emb / np.sqrt(np.square(ent_emb).sum(-1, keepdims=True))
    adj_dict['01'] = sparse.coo_matrix(adj_dict['01'], dtype=np.float32)
    adj_dict['11'] = sparse.coo_matrix(adj_dict['11'], dtype=np.float32)
    adj_33_cpu = np.matmul(ent_emb_normed, ent_emb_normed.transpose())
    adj_33_cpu = adj_33_cpu * np.float32(adj_33_cpu > 0)
    adj_dict['33'] = sparse.coo_matrix(adj_33_cpu, dtype=np.float32)
    adj_dict['22'] = adj_dict['22'].astype(np.float32)
    adj_dict['02'] = adj_dict['02'].astype(np.float32)
    adj_dict['03'] = adj_dict['03'].astype(np.float32)
    
    # 转换为 PyTorch tensor
    adj = {}
    feature = {}
    for i in adj_dict.keys():
        adj[i] = fetch_to_sparse_tensor(adj_dict, i, device)
    for i in feature_dict.keys():
        if i == "3" or i == "word_emb":
            feature[i] = fetch_to_tensor(feature_dict, i, device)
        else:
            feature[i] = fetch_to_sparse_tensor(feature_dict, i, device)
    
    print(f'[Data Loaded] time: {time.time() - start:.2f}s')
    return adj, feature, nums_node


class SimSTCModel:
    """
    SimSTC 模型封装类，提供统一的推理接口。
    
    用法:
        model = SimSTCModel.from_checkpoint(ckpt_path, data_path, device)
        preds = model.predict()
        preds_on_indices = model.predict(indices=[0, 1, 2])
    """
    
    def __init__(self, model, cls, adj, feature, labels, 
                 train_idx, valid_idx, test_idx, device):
        self.model = model
        self.cls = cls
        self.adj = adj
        self.feature = feature
        self.labels = labels
        self.train_idx = train_idx
        self.valid_idx = valid_idx
        self.test_idx = test_idx
        self.device = device
        
        # 设为评估模式
        self.model.eval()
        self.cls.eval()
    
    @classmethod
    def from_checkpoint(cls, ckpt_path, data_path, device, type_names=None):
        """
        从 checkpoint 构建模型实例。
        
        Args:
            ckpt_path: checkpoint 文件路径
            data_path: 数据目录路径
            device: torch.device
            type_names: 节点类型名称列表
        
        Returns:
            SimSTCModel 实例
        """
        if type_names is None:
            type_names = ['query', 'tag', 'word', 'entity']
        
        # 加载 checkpoint
        ckpt = load_checkpoint(ckpt_path, device)
        
        # 加载图数据
        adj, feature, nums_node = build_adj_and_features(data_path, type_names, device)
        
        # 构建 params 对象
        import types
        params = types.SimpleNamespace(
            device=device,
            drop_out=ckpt['dropout'],
            concat_word_emb=ckpt['concat_word_emb'],
            type_num_node=type_names
        )
        
        # 重建模型
        model = SHINE(adj, feature, 
                      ckpt['in_features_dim'], 
                      ckpt['out_features_dim'], 
                      params)
        model.load_state_dict(ckpt['model_state_dict'])
        model = model.to(device)
        model.eval()
        
        # 重建分类器
        classifier = Classifier(
            ckpt['in_features_dim'][-1],
            ckpt['out_features_dim'][-1],
            ckpt['out_features_dim'][0],
            ckpt['dropout']
        )
        classifier.load_state_dict(ckpt['cls_state_dict'])
        classifier = classifier.to(device)
        classifier.eval()
        
        # 加载标签和索引
        labels = ckpt['labels']
        train_idx = ckpt['train_idx']
        valid_idx = ckpt['valid_idx']
        test_idx = ckpt['test_idx']
        
        return cls(model, classifier, adj, feature, labels, 
                   train_idx, valid_idx, test_idx, device)
    
    @torch.no_grad()
    def predict(self, indices=None, return_logits=False):
        """
        对指定节点做预测。
        
        Args:
            indices: 节点索引列表，None 表示全部节点
            return_logits: 是否返回 logits 而非预测类别
        
        Returns:
            如果 return_logits=False: 预测类别列表
            如果 return_logits=True: (预测类别, logits)
        """
        # 前向传播
        refine_doc = self.model(0)
        doc_fea = torch.cat(refine_doc, dim=-1)
        output = self.cls(doc_fea)
        
        if indices is not None:
            output = output[indices]
        
        pred_ids = torch.argmax(output, dim=-1).cpu().numpy()
        
        if return_logits:
            return pred_ids, output.cpu().numpy()
        return pred_ids
    
    @torch.no_grad()
    def get_embeddings(self, indices=None):
        """
        获取节点嵌入表示。
        
        Args:
            indices: 节点索引列表，None 表示全部节点
        
        Returns:
            节点嵌入矩阵 (N, D)
        """
        refine_doc = self.model(0)
        doc_fea = torch.cat(refine_doc, dim=-1)
        
        if indices is not None:
            doc_fea = doc_fea[indices]
        
        return doc_fea.cpu().numpy()
    
    def evaluate(self, indices, labels=None):
        """
        评估指定节点上的性能。
        
        Args:
            indices: 节点索引列表
            labels: 真实标签，None 则使用 self.labels
        
        Returns:
            dict: {'acc': float, 'f1_macro': float, 'f1_micro': float}
        """
        if labels is None:
            labels = np.array([self.labels[i] for i in indices])
        
        preds = self.predict(indices=indices)
        
        acc = (preds == labels).mean()
        f1_macro = metrics.f1_score(labels, preds, average='macro')
        f1_micro = metrics.f1_score(labels, preds, average='micro')
        
        return {
            'acc': acc,
            'f1_macro': f1_macro,
            'f1_micro': f1_micro
        }


def main():
    parser = argparse.ArgumentParser(description='SimSTC Inference')
    parser.add_argument('--dataset', '-d', type=str, default='snippets',
                        help='dataset name')
    parser.add_argument('--data_path', type=str, default='./data/',
                        help='data directory')
    parser.add_argument('--ckpt', type=str, required=True,
                        help='checkpoint file path')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU id')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='verbose output')
    parser.add_argument('--output_embeddings', action='store_true',
                        help='output node embeddings to file')
    args = parser.parse_args()
    
    # 设置设备
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f'[Device] {device}')
    
    # 数据路径
    data_path = args.data_path + f'./{args.dataset}_data/'
    
    # 加载模型
    model = SimSTCModel.from_checkpoint(args.ckpt, data_path, device)
    
    # 在测试集上评估
    print('\n[Evaluating on Test Set]')
    test_results = model.evaluate(model.test_idx)
    print(f"  Accuracy:   {test_results['acc']:.4f}")
    print(f"  F1-Macro:   {test_results['f1_macro']:.4f}")
    print(f"  F1-Micro:   {test_results['f1_micro']:.4f}")
    
    # 在验证集上评估
    print('\n[Evaluating on Validation Set]')
    valid_results = model.evaluate(model.valid_idx)
    print(f"  Accuracy:   {valid_results['acc']:.4f}")
    print(f"  F1-Macro:   {valid_results['f1_macro']:.4f}")
    print(f"  F1-Micro:   {valid_results['f1_micro']:.4f}")
    
    # 在训练集上评估
    print('\n[Evaluating on Training Set]')
    train_results = model.evaluate(model.train_idx)
    print(f"  Accuracy:   {train_results['acc']:.4f}")
    print(f"  F1-Macro:   {train_results['f1_macro']:.4f}")
    print(f"  F1-Micro:   {train_results['f1_micro']:.4f}")
    
    # 详细输出
    if args.verbose:
        print('\n[Detailed Predictions on Test Set]')
        test_preds = model.predict(indices=model.test_idx[:20])
        test_labels = [model.labels[i] for i in model.test_idx[:20]]
        print(f"  First 20 predictions: {test_preds.tolist()}")
        print(f"  First 20 labels:      {test_labels}")
    
    # 输出嵌入
    if args.output_embeddings:
        emb_path = args.ckpt.replace('.pt', '_embeddings.npy')
        print(f'\n[Saving Embeddings] {emb_path}')
        embeddings = model.get_embeddings()
        np.save(emb_path, embeddings)
        print(f"  Shape: {embeddings.shape}")
    
    print('\n[Done]')


if __name__ == '__main__':
    main()
