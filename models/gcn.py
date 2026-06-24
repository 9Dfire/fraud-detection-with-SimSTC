import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter

class GCN(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(GCN, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = Parameter(
            torch.empty([in_features, out_features], dtype=torch.float),
            requires_grad=True)
        if bias:
            self.bias = Parameter(torch.empty([out_features], dtype=torch.float))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()
        self._norm_cache = {}

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def _normalize_adj(self, adj):
        adj_id = id(adj)
        if adj_id in self._norm_cache:
            return self._norm_cache[adj_id]
        adj_c = adj.coalesce()
        idx, val = adj_c.indices(), adj_c.values()
        deg = torch.zeros(adj.shape[0], device=adj.device)
        deg.scatter_add_(0, idx[0], val)
        deg_inv_sqrt = torch.pow(deg.clamp(min=1e-9), -0.5)
        new_val = val * deg_inv_sqrt[idx[0]] * deg_inv_sqrt[idx[1]]
        adj_norm = torch.sparse.FloatTensor(idx, new_val, adj.shape)
        self._norm_cache[adj_id] = adj_norm
        return adj_norm

    def forward(self, adj, inputs, identity=False):
        adj = self._normalize_adj(adj)
        if identity:
            return F.relu(torch.sparse.mm(adj, self.weight) + self.bias)
        return F.relu(torch.sparse.mm(adj, torch.sparse.mm(inputs, self.weight)) + self.bias)
