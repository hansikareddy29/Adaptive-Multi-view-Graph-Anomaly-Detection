import torch
import torch.nn as nn
import torch.nn.functional as F

from layers import GATLayer, GCNLayer


class Encoder(nn.Module):
    """2-layer encoder; GAT for the proposed model, GCN for DOMINANT."""

    def __init__(self, nfeat, nhid, dropout, encoder_type='gat'):
        super().__init__()
        layer = GATLayer if encoder_type == 'gat' else GCNLayer
        self.conv1 = layer(nfeat, nhid)
        self.conv2 = layer(nhid, nhid)
        self.dropout = dropout

    def forward(self, x, adj):
        x = F.elu(self.conv1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.elu(self.conv2(x, adj))
        return x


class AttributeDecoder(nn.Module):
    def __init__(self, nfeat, nhid, dropout):
        super().__init__()
        self.fc1 = nn.Linear(nhid, nhid)
        self.fc2 = nn.Linear(nhid, nfeat)
        self.dropout = dropout

    def hidden(self, z):
        x = F.relu(self.fc1(z))
        return F.dropout(x, self.dropout, training=self.training)

    def forward(self, z):
        return F.relu(self.fc2(self.hidden(z)))

    def errors(self, z, attrs_sparse, chunk=1024):
        """Per-node ||X_hat_i - X_i||_2 in feature chunks, with the
        sparse attribute target densified one chunk at a time so the
        dense N x F reconstruction is never materialised at once."""
        h = self.hidden(z)
        indices = attrs_sparse.indices()
        values = attrs_sparse.values()
        total = None
        for start in range(0, attrs_sparse.size(1), chunk):
            end = min(start + chunk, attrs_sparse.size(1))
            block = F.relu(h @ self.fc2.weight[start:end].t()
                           + self.fc2.bias[start:end])
            mask = (indices[1] >= start) & (indices[1] < end)
            target = torch.zeros_like(block)
            target[indices[0][mask], indices[1][mask] - start] = values[mask]
            sq = torch.sum((block - target) ** 2, dim=1)
            total = sq if total is None else total + sq
        return torch.sqrt(total + 1e-16)


class StructureDecoder(nn.Module):
    """Projects embeddings, then reconstructs adjacency via inner products.

    The inner-product matrix is N x N, so reconstruction errors are
    computed in row chunks (see ``structure_errors``) instead of
    materialising the full matrix with its autograd graph.
    """

    def __init__(self, nhid, dropout):
        super().__init__()
        self.fc1 = nn.Linear(nhid, nhid)
        self.dropout = dropout

    def project(self, z):
        x = F.relu(self.fc1(z))
        return F.dropout(x, self.dropout, training=self.training)


def structure_errors(proj, adj_sparse, deg):
    """Per-node ||A_hat_i - A_i||_2 with A_hat = proj @ proj.T.

    Computed exactly via ||A_hat_i||^2 - 2<A_hat_i, A_i> + ||A_i||^2
    = p_i^T (P^T P) p_i - 2 p_i . (A P)_i + deg_i, avoiding the dense
    N x N reconstruction matrix. ``adj_sparse`` is the binary adjacency
    with self-loops in sparse form; ``deg`` its row sums.
    """
    gram = proj.T @ proj
    self_term = torch.sum((proj @ gram) * proj, dim=1)
    cross = torch.sum(proj * torch.sparse.mm(adj_sparse, proj), dim=1)
    sq = self_term - 2 * cross + deg
    return torch.sqrt(torch.clamp(sq, min=0) + 1e-16)


class AdaptiveMultiView(nn.Module):
    """GAT encoder + decoupled decoders + per-node adaptive alpha.

    alpha_i in (0, 1) is learned from node i's embedding and weights the
    attribute vs structure reconstruction error in the final anomaly
    score (see run.py). The DOMINANT baseline (encoder_type='gcn',
    adaptive=False) shares the decoders and scoring protocol but uses a
    GCN encoder and fixed equal error weights.
    """

    def __init__(self, feat_size, hidden_size, dropout,
                 encoder_type='gat', adaptive=True):
        super().__init__()
        self.shared_encoder = Encoder(feat_size, hidden_size, dropout, encoder_type)
        self.attr_decoder = AttributeDecoder(feat_size, hidden_size, dropout)
        self.struct_decoder = StructureDecoder(hidden_size, dropout)
        self.adaptive = adaptive
        if adaptive:
            self.alpha_layer = nn.Linear(hidden_size, 1)

    def forward(self, x, adj, x_sparse=None):
        z = self.shared_encoder(x_sparse if x_sparse is not None else x, adj)
        x_hat = None  # attribute errors via attr_decoder.errors(z, x)
        proj = self.struct_decoder.project(z)
        if self.adaptive:
            alpha = torch.sigmoid(self.alpha_layer(z)).squeeze(1)
        else:
            alpha = torch.full((z.size(0),), 0.5, device=z.device)
        return proj, x_hat, z, alpha
