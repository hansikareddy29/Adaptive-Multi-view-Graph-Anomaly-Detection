import torch
import numpy as np
from sklearn.metrics import roc_auc_score
import argparse

from model import Dominant
from utils import load_anomaly_detection_dataset, subgraph_score


def train_dominant(args):

    adj, attrs, label, _ = load_anomaly_detection_dataset(args.dataset)

    adj = torch.FloatTensor(adj)
    attrs = torch.FloatTensor(attrs)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    adj = adj.to(device)
    attrs = attrs.to(device)

    model = Dominant(
        feat_size=attrs.size(1),
        hidden_size=args.hidden_dim,
        dropout=args.dropout
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(args.epoch):

        model.train()
        optimizer.zero_grad()

        # 🔥 Forward
        A_hat, X_hat, z, alpha = model(attrs, adj)

        # 🔥 Compute errors (NO NORMALIZATION HERE)
        attr_err = torch.sqrt(torch.sum((X_hat - attrs) ** 2, dim=1))
        struct_err = torch.sqrt(torch.sum((A_hat - adj) ** 2, dim=1))

        # 🔥 Balanced training loss
        loss = torch.mean(0.3 * attr_err + 0.7 * struct_err)

        loss.backward()
        optimizer.step()

        print(
            f"Epoch: {epoch:04d}",
            f"loss: {loss.item():.5f}",
            f"struct_mean: {struct_err.mean().item():.5f}",
            f"attr_mean: {attr_err.mean().item():.5f}"
        )

        # 🔥 Evaluation
        if epoch % 10 == 0 or epoch == args.epoch - 1:
            model.eval()

            with torch.no_grad():
                A_hat, X_hat, z, alpha = model(attrs, adj)

                # 🔥 Recompute errors
                attr_err = torch.sqrt(torch.sum((X_hat - attrs) ** 2, dim=1))
                struct_err = torch.sqrt(torch.sum((A_hat - adj) ** 2, dim=1))

                # 🔥 NORMALIZE ONLY HERE
                attr_err = (attr_err - attr_err.mean()) / (attr_err.std() + 1e-8)
                struct_err = (struct_err - struct_err.mean()) / (struct_err.std() + 1e-8)

                # 🔥 Subgraph score
                sub_score = subgraph_score(z, adj)

                # 🔥 Normalize subgraph
                sub_score = (sub_score - sub_score.mean()) / (sub_score.std() + 1e-8)

                # 🔥 Final anomaly score
                final_score = (
                    0.4 * attr_err +
                    0.4 * struct_err +
                    0.2 * sub_score
                
                )

                score = final_score.detach().cpu().numpy()

                auc = roc_auc_score(label, score)

                print(f"Epoch: {epoch:04d} AUC: {auc:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset', default='BlogCatalog')
    parser.add_argument('--hidden_dim', type=int, default=32)
    parser.add_argument('--epoch', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--device', default='cpu')

    args = parser.parse_args()

    train_dominant(args)