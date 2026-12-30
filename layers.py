import torch
import torch.nn as nn
import torch.nn.functional as F


def _segment_softmax(scores, index, num_nodes):
    """Softmax of edge scores grouped by target node.

    Only edges present in ``index`` participate, which is exactly masked
    attention: non-neighbours receive zero attention weight instead of the
    mass they previously got from softmaxing a dense zero-filled matrix.
    """
    max_per_node = torch.full(
        (num_nodes,), float('-inf'), dtype=scores.dtype, device=scores.device
    )
    max_per_node.scatter_reduce_(0, index, scores, reduce='amax', include_self=True)
    exp = torch.exp(scores - max_per_node[index])
    denom = torch.zeros(num_nodes, dtype=scores.dtype, device=scores.device)
    denom.index_add_(0, index, exp)
    return exp / (denom[index] + 1e-16)


class GATLayer(nn.Module):
    """Single-head graph attention layer with masked (edge-only) softmax.

    ``adj`` is the dense adjacency (with self-loops); attention is computed
    only over its non-zero entries, so a node attends to itself and its
    neighbours and to nothing else. The sparse edge formulation is also
    far cheaper than materialising an N x N attention matrix.
    """

    def __init__(self, in_features, out_features):
        super().__init__()
        self.W = nn.Linear(in_features, out_features, bias=False)
        self.a = nn.Parameter(torch.zeros(size=(2 * out_features, 1)))
        nn.init.xavier_uniform_(self.a.data)

    def forward(self, h, adj):
        # Sparse attribute input (first layer) avoids a dense N x F product
        Wh = torch.sparse.mm(h, self.W.weight.t()) if h.is_sparse else self.W(h)
        # adj may be a precomputed edge_index (E, 2) or a dense adjacency
        edge_index = adj if adj.dim() == 2 and adj.size(1) == 2 \
            and adj.dtype == torch.long else adj.nonzero(as_tuple=False)
        dst, src = edge_index[:, 0], edge_index[:, 1]

        e = F.leaky_relu(
            torch.matmul(torch.cat([Wh[dst], Wh[src]], dim=1), self.a).squeeze(1)
        )
        alpha = _segment_softmax(e, dst, h.size(0))

        out = torch.zeros_like(Wh)
        out.index_add_(0, dst, alpha.unsqueeze(1) * Wh[src])
        return F.elu(out)


class GCNLayer(nn.Module):
    """Graph convolution layer (DOMINANT baseline encoder).

    ``adj`` is the symmetrically normalised adjacency with self-loops,
    applied as a sparse matrix multiply when given in sparse form.
    """

    def __init__(self, in_features, out_features):
        super().__init__()
        self.W = nn.Linear(in_features, out_features, bias=False)
        nn.init.xavier_uniform_(self.W.weight.data)

    def forward(self, h, adj):
        support = torch.sparse.mm(h, self.W.weight.t()) if h.is_sparse else self.W(h)
        if adj.is_sparse:
            out = torch.sparse.mm(adj, support)
        else:
            out = torch.matmul(adj, support)
        return F.elu(out)
