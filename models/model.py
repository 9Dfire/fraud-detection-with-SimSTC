import torch
import torch.nn as nn
import torch.nn.functional as F
from util import aggregate, sparse_rowwise_softmax
from models.gcn import GCN

class SHINE(nn.Module):
    def __init__(self, adj_dict, features_dict, in_features_dim, out_features_dim, params):
        super(SHINE, self).__init__()
        self.adj = adj_dict
        self.feature = features_dict
        self.in_features_dim = in_features_dim
        self.out_features_dim = out_features_dim
        self.type_num = len(params.type_num_node)
        self.drop_out = params.drop_out
        self.concat_word_emb = params.concat_word_emb

        self.device = params.device
        self.GCNs = nn.ModuleList()
        self.GCNs_2 = nn.ModuleList()

        for i in range(1, self.type_num):
            self.GCNs.append(GCN(self.in_features_dim[i], self.out_features_dim[i]).to(self.device))
            self.GCNs_2.append(GCN(self.out_features_dim[i], self.out_features_dim[i]).to(self.device))

        # 可学习聚合温度（tag/word/entity 各一个）
        self.agg_temperatures = nn.ParameterList([
            nn.Parameter(torch.ones(1)) for _ in range(3)
        ])
        # 类型级注意力
        self.type_attn = nn.Linear(3, 3)

    def _gcn_forward(self, adj):
        """GCN 前向：对 tag/word/entity 三类节点计算嵌入"""
        output = []
        for i in range(self.type_num - 1):
            adj_ii = adj[str(i + 1) + str(i + 1)]
            feat = self.feature[str(i + 1)]
            identity = (i == 0 or i == 1)
            temp_emb = F.dropout(self.GCNs_2[i](
                adj_ii, self.GCNs[i](adj_ii, feat, identity=identity)),
                p=self.drop_out, training=self.training)
            if i == 1 and self.concat_word_emb:
                temp_emb = torch.cat([temp_emb, self.feature['word_emb']], dim=-1)
            output.append(temp_emb)
        return output

    def _aggregate_with_attention(self, adj, gcn_output):
        """温度 softmax 聚合 + 类型级注意力加权"""
        temps = [t.clamp(min=0.1) for t in self.agg_temperatures]
        agg = aggregate(adj, gcn_output, self.type_num - 1, temperatures=temps)
        summaries = torch.stack([a.mean(dim=-1) for a in agg], dim=-1)  # (N, 3)
        attn = F.softmax(self.type_attn(summaries), dim=-1)             # (N, 3)
        return [agg[i] * attn[:, i:i+1] for i in range(len(agg))]

    def embed_component(self):
        gcn_output = self._gcn_forward(self.adj)
        return self._aggregate_with_attention(self.adj, gcn_output)
    
    def set_adj(self, adj_dict):
        self.adj = adj_dict

    def forward(self, epoch):
        return self.embed_component()

    def embed_component_with_adj(self, adj_override):
        """使用外部邻接矩阵进行前向传播（用于扰动推理）"""
        gcn_output = self._gcn_forward(adj_override)
        return self._aggregate_with_attention(adj_override, gcn_output)

    def forward_with_adj(self, adj_override):
        """使用外部邻接矩阵推理（冻结模型参数，仅替换Query关联）"""
        return self.embed_component_with_adj(adj_override)
