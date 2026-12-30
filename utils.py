import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import torch


def load_anomaly_detection_dataset(dataset, datadir='data'):
    """Return (adj_norm, features, labels, adj) as in the original code.

    adj_norm: symmetrically normalised adjacency with self-loops (dense).
    adj:      binary adjacency with self-loops (dense).
    """
    data_mat = sio.loadmat(f'{datadir}/{dataset}.mat')
    adj = data_mat['Network']
    feat = data_mat['Attributes']
    truth = data_mat['Label'].flatten()

    # Keep everything sparse: dense adjacency for ACM (16k nodes) is
    # >1 GB per matrix and OOMs small machines.
    adj_norm = normalize_adj(adj + sp.eye(adj.shape[0]))
    adj = (adj + sp.eye(adj.shape[0])).tocoo()
    feat = sp.coo_matrix(feat)
    return adj_norm, feat, truth, adj


def normalize_adj(adj):
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()


def to_sparse(mat):
    """Scipy sparse (or dense) matrix -> sparse torch tensor."""
    coo = sp.coo_matrix(mat)
    indices = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
    values = torch.tensor(coo.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, coo.shape).coalesce()


def subgraph_score(z, adj_sparse, deg):
    """Squared distance of each embedding from its neighbourhood mean."""
    neighbor_mean = torch.sparse.mm(adj_sparse, z) / (deg.unsqueeze(1) + 1e-8)
    return torch.norm(z - neighbor_mean, dim=1) ** 2
