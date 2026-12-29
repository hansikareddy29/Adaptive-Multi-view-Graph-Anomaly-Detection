import torch.nn as nn
import torch.nn.functional as F
import torch
from layers import GATLayer

class Encoder(nn.Module):
    def __init__(self, nfeat, nhid, dropout):
        super(Encoder, self).__init__()

        self.gat1 = GATLayer(nfeat, nhid)
        self.gat2 = GATLayer(nhid, nhid)
        self.dropout = dropout

    def forward(self, x, adj):
        x = F.elu(self.gat1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.elu(self.gat2(x, adj))
        return x


class Attribute_Decoder(nn.Module):
    def __init__(self, nfeat, nhid, dropout):
        super(Attribute_Decoder, self).__init__()

        self.gc1 = nn.Linear(nhid, nhid)
        self.gc2 = nn.Linear(nhid, nfeat)
        self.dropout = dropout

    def forward(self, x, adj):
        x = F.relu(self.gc1(x))
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(self.gc2(x))
        return x


class Structure_Decoder(nn.Module):
    def __init__(self, nhid, dropout):
        super(Structure_Decoder, self).__init__()

        self.gc1 = nn.Linear(nhid, nhid)
        self.dropout = dropout

    def forward(self, x, adj):
        x = F.relu(self.gc1(x))
        x = F.dropout(x, self.dropout, training=self.training)
        x = x @ x.T
        return x


class Dominant(nn.Module):
    def __init__(self, feat_size, hidden_size, dropout):
        super(Dominant, self).__init__()
        
        self.shared_encoder = Encoder(feat_size, hidden_size, dropout)
        self.attr_decoder = Attribute_Decoder(feat_size, hidden_size, dropout)
        self.struct_decoder = Structure_Decoder(hidden_size, dropout)

        # NEW: adaptive alpha
        self.alpha_layer = nn.Linear(hidden_size, 1)
    
    def forward(self, x, adj):
        z = self.shared_encoder(x, adj)

        x_hat = self.attr_decoder(z, adj)
        struct_reconstructed = self.struct_decoder(z, adj)

        alpha = torch.sigmoid(self.alpha_layer(z))

        return struct_reconstructed, x_hat, z, alpha