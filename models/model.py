import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import aggregate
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

    def embed_component(self, norm=True):
        output = []
        for i in range(self.type_num - 1):
            # Is this better use to concat the identity and word embeddings before aggregating?
            if i == 1 and self.concat_word_emb:
                temp_emb = torch.cat([
                    F.dropout(self.GCNs_2[i](self.adj[str(i + 1) + str(i + 1)],
                                self.GCNs[i](self.adj[str(i + 1) + str(i + 1)], self.feature[str(i + 1)], identity=True)),
                                p=self.drop_out, training=self.training), self.feature['word_emb']], dim=-1)

                output.append(temp_emb)     
            elif i == 0:
                temp_emb = F.dropout(self.GCNs_2[i](self.adj[str(i + 1) + str(i + 1)],
                            self.GCNs[i](self.adj[str(i + 1) + str(i + 1)],self.feature[str(i + 1)], identity=True)),
                            p=self.drop_out, training=self.training)
                output.append(temp_emb)       
            else:
                temp_emb = F.dropout(self.GCNs_2[i](self.adj[str(i + 1) + str(i + 1)],
                                self.GCNs[i](self.adj[str(i + 1) + str(i + 1)],self.feature[str(i + 1)])),
                                p=self.drop_out, training=self.training)
                output.append(temp_emb)
        refined_text_input = aggregate(self.adj, output, self.type_num - 1) 
        if norm:
            refined_text_input_normed = []
            for i in range(self.type_num - 1):
                refined_text_input_normed.append(refined_text_input[i] / (refined_text_input[i].norm(p=2, dim=-1,keepdim=True) + 1e-9))
        else:
            refined_text_input_normed = refined_text_input
        return refined_text_input_normed
    
    def forward(self, epoch):
        refined_text_input_normed = self.embed_component()

        return refined_text_input_normed #Doc_features

    def embed_component_with_adj(self, adj_override, norm=True):
        """使用外部邻接矩阵进行前向传播（用于扰动推理）"""
        output = []
        for i in range(self.type_num - 1):
            adj_ii = adj_override[str(i + 1) + str(i + 1)]
            adj_0i = adj_override[str(0) + str(i + 1)]
            if i == 1 and self.concat_word_emb:
                temp_emb = torch.cat([
                    F.dropout(self.GCNs_2[i](adj_ii,
                                self.GCNs[i](adj_ii, self.feature[str(i + 1)], identity=True)),
                                p=self.drop_out, training=self.training), self.feature['word_emb']], dim=-1)
                output.append(temp_emb)
            elif i == 0:
                temp_emb = F.dropout(self.GCNs_2[i](adj_ii,
                            self.GCNs[i](adj_ii, self.feature[str(i + 1)], identity=True)),
                            p=self.drop_out, training=self.training)
                output.append(temp_emb)
            else:
                temp_emb = F.dropout(self.GCNs_2[i](adj_ii,
                                self.GCNs[i](adj_ii, self.feature[str(i + 1)])),
                                p=self.drop_out, training=self.training)
                output.append(temp_emb)
        # Use override adj for aggregation too
        aggregate_output = []
        for i in range(self.type_num - 1):
            adj_0i = adj_override[str(0) + str(i + 1)]
            aggregate_output.append(torch.sparse.mm(adj_0i, output[i]))
        if norm:
            refined = []
            for i in range(self.type_num - 1):
                refined.append(aggregate_output[i] / (aggregate_output[i].norm(p=2, dim=-1, keepdim=True) + 1e-9))
        else:
            refined = aggregate_output
        return refined

    def forward_with_adj(self, adj_override):
        """使用外部邻接矩阵推理（冻结模型参数，仅替换Query关联）"""
        return self.embed_component_with_adj(adj_override)
