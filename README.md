# TypiClust (TPCRP) — Reproduction and Evaluation on CIFAR-10

*March 2025*

Reproduction and evaluation of **TypiClust** for low-budget active learning on CIFAR-10, following Van Engelen & Hoos (2022). This repository implements **TPCRP** (TypiClust with a SimCLR-pretrained ResNet-18 backbone and K-means clustering), compares it against random labelling across several learning frameworks, and includes an experimental **uncertainty-aware modification** to the selection strategy.

The work is motivated by the paper’s central claim that optimal active learning (AL) strategies depend on annotation budget: under tight budgets, diverse and *typical* examples outperform uncertainty-based sampling, whereas high-budget regimes favour less representative, more uncertain points—a “phase transition” in how labels should be chosen.

## Background

In low-budget AL—the “cold start” where only a handful of labels are available—classical uncertainty sampling often fails to beat random selection. Labelling is expensive in practice (expert time, medical imaging, drug discovery, etc.), so choosing *which* points to annotate matters as much as the model itself.

TypiClust addresses this by combining self-supervised representations, clustering for diversity, and density-based typicality so that each query batch covers the data distribution while favouring points in dense embedding regions (easy to generalise from), rather than ambiguous boundary points.

## Approach (TPCRP)

TPCRP is the CIFAR-10 variant used here: **SimCLR** for embeddings, then **K-means** for clustering. Selection proceeds in three steps:

1. **Representation learning** — A ResNet-18 is pretrained with SimCLR on the full unlabelled pool. Embeddings are taken from the L2-normalised penultimate layer (512-d), not the projection head.
2. **Clustering for diversity** — Embeddings are clustered into \(|L_{i-1}| + B\) groups with K-means, where \(L_{i-1}\) is the labelled set at the previous round and \(B\) is the query budget.
3. **Querying typical examples** — Until the budget is exhausted: among clusters with the fewest already-labelled points, pick the largest cluster; within it, select the unlabelled point with highest typicality (inverse of the mean distance to its \(k = \min(20, \text{cluster size})\) nearest neighbours in that cluster).

Core implementation: `al/typiclust.py` (with `al/representation.py`, `al/clustering.py`).

## Repository structure

| Path | Role |
|------|------|
| `al/` | TPCRP selection, SimCLR loading, embedding extraction, clustering |
| `models/` | ResNet-18 / SimCLR model definitions |
| `experiments/` | Reproduction scripts: fully supervised, self-supervised (linear probe), FlexMatch semi-supervised |
| `modification/` | Uncertainty + typicality hybrid selector and related experiments |
| `results/` | Saved accuracy curves from evaluation runs |

## Experiments and findings

**Dataset:** CIFAR-10.

**Protocol:** Active learning over multiple iterations; each method compared to **random** labelling with the same budget. Results are averaged over **10 repetitions** where noted. Test accuracy is reported on the held-out test set.

**Settings evaluated:**

- **Fully supervised** — Fine-tune a classifier on the growing labelled set (budgets 10 and 50 labels per iteration).
- **Self-supervised** — Fixed SimCLR embeddings; train a linear classifier only on labelled points.
- **Semi-supervised (FlexMatch)** — Integration with the FlexMatch pipeline; reproduction in this repo was **not completed** to the paper’s training schedule (insufficient iterations), so semi-supervised numbers here should be treated as preliminary.

**Final-iteration accuracy (reproduction vs. paper vs. random):**

| Setting (budget) | This work | Paper | Random |
|------------------|-----------|-------|--------|
| Fully supervised (10) | 26.99% | 28.00% | 23.55% |
| Fully supervised (50) | 38.19% | 40.00% | 33.71% |
| Self-supervised embedding | 78.88% | 75.00% | 55.87% |

Reproduced results track the original paper closely and consistently improve on random sampling in the low-budget fully supervised regime. Across frameworks, **TPCRP outperforms random selection** when accuracy is plotted over active learning iterations (see `results/`).

![Fully supervised active learning (budget 50 per iteration): TPCRP vs. random](results/fully-supervised/fully_supervised_50.png)

## Modified selection strategy

The baseline TPCRP rule skips entire clusters that already contain any labelled point. That enforces diversity but can discard useful regions when cluster assignments change or when initial labels are not representative of their cluster.

**Proposed change** (in `modification/`):

- Use the current model to score uncertainty (entropy) on unlabelled candidates.
- Cluster a subsample in embedding space; per cluster, retain points above the mean uncertainty.
- Among those, select the most typical point (same typicality idea as TPCRP).
- SimCLR embeddings and K-means remain as in TPCRP.

**Outcome:** The modified selector did not clearly beat the standard TPCRP implementation; learning curves level off near the same accuracy. Using the full cluster for typicality (rather than a restricted neighbour set) appeared to help overall, but combining uncertainty filtering with typicality did not yield a consistent gain in these experiments. Further variants (e.g. selecting among high-uncertainty k-NN neighbourhoods) are left for future work.

## Limitations and future work

- **Budget-dependent strategies** — Hybrid or adaptive selectors that switch between typicality-based and uncertainty-based querying as the labelled pool grows.
- **Semi-supervised** — Complete FlexMatch training to match the paper’s semi-supervised TypiClust results.
- **Modification** — Refine how model uncertainty and embedding typicality interact within fixed cluster counts.

## References

1. Van Engelen, J. E., Hoos, H. H. (2022). *TypiClust: Cost-Effective Active Learning via Clustering and Typicality.* arXiv:2202.02794.
2. Chen, T., et al. (2020). *A Simple Framework for Contrastive Learning of Visual Representations (SimCLR).* arXiv:2005.12320.
3. Zhang, J., et al. (2021). *FlexMatch: Boosting Semi-Supervised Learning with Curriculum Pseudo Labeling.* arXiv:2110.08263.
