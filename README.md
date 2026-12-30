# Adaptive Multi-View Graph Anomaly Detection

Unsupervised anomaly detection on attributed graphs, extending the
DOMINANT autoencoder design (Ding et al., SDM 2019) with a graph
attention encoder and a per-node adaptive scoring weight.

## Architecture

- **Encoder (proposed):** 2-layer single-head GAT with masked attention —
  the softmax runs only over each node's actual neighbours (plus
  self-loop), so non-neighbours receive zero attention weight.
- **Decoders:** separate attribute and structure decoders over the shared
  embedding (decoupled reconstruction, as in DOMINANT).
- **Adaptive alpha:** a learned per-node weight
  `alpha_i = sigmoid(Linear(z_i))` balances attribute vs structure
  reconstruction error in the anomaly score:
  `score = 0.8 * (alpha * attr_err + (1 - alpha) * struct_err) + 0.2 * subgraph_score`
  with z-normalised error terms. The subgraph term is the squared
  distance of a node's embedding from its neighbourhood mean.
- **Training loss:** `mean(0.3 * attr_err + 0.7 * struct_err)`
  (alpha is applied in the score, not the loss, so the model cannot
  game the loss by shifting alpha toward the smaller error).

### Difference from DOMINANT

DOMINANT uses a GCN encoder and a fixed global weight for the two
reconstruction errors. This model replaces the GCN encoder with masked
GAT attention and makes the error weighting per-node and learned. The
DOMINANT baseline below is re-implemented in this codebase
(`--model dominant`: GCN encoder, alpha fixed at 0.5, i.e. the original
0.4/0.4/0.2 weighting) and evaluated under the identical protocol, so
the comparison is measured, not cited from the paper.

## Datasets

In `data/`: BlogCatalog (5,196 nodes, 298 anomalies),
Flickr (7,575 nodes, 445 anomalies), ACM (16,484 nodes, 597 anomalies).

## Evaluation protocol

Fixed 100 epochs, metrics computed once at the final epoch, labels used
only for scoring (no best-epoch selection). 5 seeds (0-4), mean ± std.
Hyperparameters: hidden_dim=32, lr=1e-3, dropout=0.2.
Full per-seed results: [`results/results.json`](results/results.json).

## Results (mean ± std over 5 seeds)

| Dataset | Model | ROC-AUC | PR-AUC | Precision@K* | Recall@K* | Precision@100 |
|---|---|---|---|---|---|---|
| BlogCatalog | **Proposed (GAT + adaptive alpha)** | **0.8051 ± 0.0020** | **0.3197 ± 0.0193** | **0.3711 ± 0.0165** | **0.3711 ± 0.0165** | **0.5840 ± 0.0206** |
| BlogCatalog | DOMINANT (GCN baseline) | 0.7808 ± 0.0002 | 0.2485 ± 0.0007 | 0.3490 ± 0.0000 | 0.3490 ± 0.0000 | 0.3900 ± 0.0000 |
| Flickr | **Proposed (GAT + adaptive alpha)** | **0.7870 ± 0.0055** | **0.2900 ± 0.0196** | 0.3474 ± 0.0204 | 0.3474 ± 0.0204 | **0.5980 ± 0.0621** |
| Flickr | DOMINANT (GCN baseline) | 0.7190 ± 0.0006 | 0.2520 ± 0.0004 | **0.3721 ± 0.0018** | **0.3721 ± 0.0018** | 0.4760 ± 0.0049 |
| ACM | **Proposed (GAT + adaptive alpha)** | **0.8882 ± 0.0038** | **0.2240 ± 0.0084** | **0.2486 ± 0.0153** | **0.2486 ± 0.0153** | **0.4180 ± 0.0319** |
| ACM | DOMINANT (GCN baseline) | 0.8823 ± 0.0000 | 0.1732 ± 0.0001 | 0.2077 ± 0.0021 | 0.2077 ± 0.0021 | 0.1400 ± 0.0000 |

\* K = number of true anomalies in the dataset (so Precision@K = Recall@K).

ROC-AUC improvement over the same-protocol DOMINANT baseline:
BlogCatalog +2.4 points, Flickr +6.8 points, ACM +0.6 points.

Honest caveats: learned alpha varies only slightly across nodes within a
run (per-node std ≈ 0.003), so most of the gain appears to come from the
GAT encoder rather than the adaptive weighting; on Flickr,
Precision@K at K = #anomalies is lower than the baseline despite the
higher ROC-AUC.

## How to run

```bash
pip install -r requirements.txt

# Single run
python run.py --dataset BlogCatalog --model proposed --seed 0
python run.py --dataset BlogCatalog --model dominant --seed 0

# Full benchmark: 3 datasets x 5 seeds x 2 models -> results/results.json
# (checkpointed after every seed; re-running resumes)
python run.py --all
```

Implementation notes: adjacency and attributes are kept sparse
throughout; structure reconstruction error is computed exactly via a
Gram-matrix identity and attribute error in feature chunks, so the
dense N x N / N x F reconstructions are never materialised (ACM fits
comfortably on CPU).

## Reference

Ding, K., Li, J., Bhanushali, R., & Liu, H. (2019). Deep Anomaly
Detection on Attributed Networks. *SIAM International Conference on
Data Mining (SDM)*.
