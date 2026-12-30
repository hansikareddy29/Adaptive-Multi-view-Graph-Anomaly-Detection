"""Train/evaluate the adaptive multi-view model and the DOMINANT baseline.

Honest evaluation protocol: fixed epoch count, metrics computed once at
the final epoch, labels used only for scoring (never for model/epoch
selection). Multi-seed runs report mean +/- std.

Single run:
    python run.py --dataset BlogCatalog --model proposed --seed 0
Full benchmark (3 datasets x 5 seeds x 2 models -> results/results.json):
    python run.py --all
"""
import argparse
import json
import os
import random

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from model import AdaptiveMultiView, structure_errors
from utils import load_anomaly_detection_dataset, subgraph_score, to_sparse

# Original hyperparameters, unchanged.
DEFAULTS = dict(hidden_dim=32, epoch=100, lr=1e-3, dropout=0.2)
DATASETS = ['BlogCatalog', 'Flickr', 'ACM']
SEEDS = [0, 1, 2, 3, 4]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def precision_recall_at_k(label, score, k):
    k = min(k, len(label))
    top_k = np.argsort(-score)[:k]
    hits = label[top_k].sum()
    precision = hits / k
    recall = hits / max(label.sum(), 1)
    return float(precision), float(recall)


def compute_metrics(label, score):
    n_anom = int(label.sum())
    p_anom, r_anom = precision_recall_at_k(label, score, n_anom)
    p_100, r_100 = precision_recall_at_k(label, score, 100)
    return {
        'roc_auc': float(roc_auc_score(label, score)),
        'pr_auc': float(average_precision_score(label, score)),
        'precision_at_n_anom': p_anom,
        'recall_at_n_anom': r_anom,
        'precision_at_100': p_100,
        'recall_at_100': r_100,
    }


def anomaly_score(model, attrs, attrs_sparse, encoder_adj, adj, adj_sparse, deg):
    """Final-epoch anomaly score.

    score = 0.8 * (alpha * attr_err + (1 - alpha) * struct_err)
          + 0.2 * subgraph_score        (all terms z-normalised)

    For the proposed model alpha is per-node and learned; for the
    DOMINANT baseline alpha = 0.5, recovering the original fixed
    0.4 / 0.4 / 0.2 weighting under the same protocol.
    """
    model.eval()
    with torch.no_grad():
        proj, x_hat, z, alpha = model(attrs, encoder_adj, attrs_sparse)
        attr_err = model.attr_decoder.errors(z, attrs_sparse)
        struct_err = structure_errors(proj, adj_sparse, deg)
        sub = subgraph_score(z, adj_sparse, deg)

        def zscore(v):
            return (v - v.mean()) / (v.std() + 1e-8)

        score = 0.8 * (alpha * zscore(attr_err)
                       + (1 - alpha) * zscore(struct_err)) \
            + 0.2 * zscore(sub)
    return score.cpu().numpy(), alpha.cpu().numpy()


def train_one(dataset, model_name, seed, hidden_dim=32, epoch=100,
              lr=1e-3, dropout=0.2, datadir='data', verbose=False):
    set_seed(seed)
    adj_norm, attrs_np, label, adj_np = load_anomaly_detection_dataset(
        dataset, datadir)
    adj = None  # dense adjacency never materialised (ACM would OOM)
    attrs = None
    adj_sparse = to_sparse(adj_norm)
    adj_binary_sparse = to_sparse(adj_np)
    deg = torch.FloatTensor(np.asarray(adj_np.sum(1)).flatten())
    attrs_sparse = to_sparse(attrs_np)

    if model_name == 'proposed':
        model = AdaptiveMultiView(attrs_sparse.size(1), hidden_dim, dropout,
                                  encoder_type='gat', adaptive=True)
        encoder_adj = adj_binary_sparse.indices().t().contiguous()
    elif model_name == 'dominant':
        model = AdaptiveMultiView(attrs_sparse.size(1), hidden_dim, dropout,
                                  encoder_type='gcn', adaptive=False)
        encoder_adj = adj_sparse
    else:
        raise ValueError(model_name)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epoch):
        model.train()
        optimizer.zero_grad()
        proj, x_hat, z, alpha = model(attrs, encoder_adj, attrs_sparse)
        attr_err = model.attr_decoder.errors(z, attrs_sparse)
        struct_err = structure_errors(proj, adj_binary_sparse, deg)
        # Original balanced training loss, unchanged. Alpha is applied
        # in the anomaly score, not the loss, so the model cannot game
        # the loss by shifting alpha toward the smaller error.
        loss = torch.mean(0.3 * attr_err + 0.7 * struct_err)
        loss.backward()
        optimizer.step()
        if verbose and (ep % 20 == 0 or ep == epoch - 1):
            print(f'  epoch {ep:03d} loss {loss.item():.5f}')

    score, alpha = anomaly_score(model, attrs, attrs_sparse, encoder_adj, adj, adj_binary_sparse, deg)
    metrics = compute_metrics(label, score)
    metrics['alpha_mean'] = float(alpha.mean())
    metrics['alpha_std'] = float(alpha.std())
    return metrics


def run_all(datadir='data', out='results/results.json'):
    results = {
        'config': {
            **DEFAULTS,
            'seeds': SEEDS,
            'protocol': 'fixed epochs, final-epoch metrics, labels used '
                        'only for scoring; mean +/- std over seeds',
            'score': '0.8*(alpha*attr_err + (1-alpha)*struct_err) '
                     '+ 0.2*subgraph, z-normalised terms; alpha per-node '
                     'learned (proposed) vs 0.5 fixed (dominant)',
            'loss': 'mean(0.3*attr_err + 0.7*struct_err), as original',
            'device': 'cpu',
        },
        'datasets': {},
    }
    # Resume from a previous partial run if present (checkpointed
    # after every seed, so an interrupted benchmark loses <1 run).
    if os.path.exists(out):
        with open(out) as f:
            previous = json.load(f)
        results['datasets'] = previous.get('datasets', {})

    def checkpoint():
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, 'w') as f:
            json.dump(results, f, indent=2)

    for dataset in DATASETS:
        _, _, label, _ = load_anomaly_detection_dataset(dataset, datadir)
        entry = results['datasets'].setdefault(
            dataset, {'n_nodes': int(len(label)),
                      'n_anomalies': int(label.sum()), 'models': {}})
        for model_name in ['proposed', 'dominant']:
            model_entry = entry['models'].setdefault(
                model_name, {'per_seed': [], 'summary': {}})
            per_seed = model_entry['per_seed']
            for seed in SEEDS:
                if seed < len(per_seed):
                    print(f'{dataset} {model_name} seed {seed} done, skip',
                          flush=True)
                    continue
                print(f'{dataset} {model_name} seed {seed} ...', flush=True)
                m = train_one(dataset, model_name, seed, datadir=datadir,
                              **DEFAULTS)
                per_seed.append(m)
                print(f'  ROC-AUC {m["roc_auc"]:.4f} PR-AUC {m["pr_auc"]:.4f}',
                      flush=True)
                checkpoint()
            summary = {}
            for key in per_seed[0]:
                vals = [m[key] for m in per_seed]
                summary[key] = {'mean': float(np.mean(vals)),
                                'std': float(np.std(vals))}
            model_entry['summary'] = summary
            checkpoint()

    print(f'Wrote {out}')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='BlogCatalog')
    parser.add_argument('--model', default='proposed',
                        choices=['proposed', 'dominant'])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--hidden_dim', type=int, default=DEFAULTS['hidden_dim'])
    parser.add_argument('--epoch', type=int, default=DEFAULTS['epoch'])
    parser.add_argument('--lr', type=float, default=DEFAULTS['lr'])
    parser.add_argument('--dropout', type=float, default=DEFAULTS['dropout'])
    parser.add_argument('--all', action='store_true',
                        help='run full benchmark and write results/results.json')
    args = parser.parse_args()

    if args.all:
        run_all()
    else:
        m = train_one(args.dataset, args.model, args.seed,
                      hidden_dim=args.hidden_dim, epoch=args.epoch,
                      lr=args.lr, dropout=args.dropout, verbose=True)
        print(json.dumps(m, indent=2))
