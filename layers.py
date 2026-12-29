import math

import torch

from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module

import torch.nn as nn
import torch.nn.functional as F


import torch
import torch.nn as nn
import torch.nn.functional as F

class GATLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(GATLayer, self).__init__()

        self.W = nn.Linear(in_features, out_features, bias=False)
        self.a = nn.Parameter(torch.zeros(size=(2*out_features, 1)))
        nn.init.xavier_uniform_(self.a.data)

    def forward(self, h, adj):
        Wh = self.W(h)  # (N, out_features)

        # get edges only (sparse)
        edge_index = adj.nonzero(as_tuple=False)  # (E, 2)

        Wh_i = Wh[edge_index[:, 0]]
        Wh_j = Wh[edge_index[:, 1]]

        # attention score
        e = F.leaky_relu(
            torch.matmul(torch.cat([Wh_i, Wh_j], dim=1), self.a).squeeze()
        )

        # softmax per node
        attention = torch.zeros_like(adj)

        attention[edge_index[:, 0], edge_index[:, 1]] = e

        attention = F.softmax(attention, dim=1)

        h_prime = torch.matmul(attention, Wh)

        return F.elu(h_prime)