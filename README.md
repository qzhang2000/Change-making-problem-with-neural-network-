# Learning Orderly Coin Systems — NumPy from scratch + PyTorch

We frame the paper’s setting **The change-making problem for six coin values and beyond** as ML:
**Given** a 6-coin system `C=(1,c2,c3,c4,c5,c6)`, **predict** whether it is **orderly** (greedy uses the minimum number of coins for all `v`).

## Ground-truth labeling (exact)
We rely on the paper’s finite window: if a counterexample exists, the **smallest** one lies in the range
`c3 < v < c5 + c6`. We scan only this interval to decide orderliness.  
This makes dataset creation exact but still fast for small coin magnitudes.

## Files
- `change_making_utils.py` — greedy/optimal counters, smallest counterexample, dataset generator & features.
- `change_making_numpy.py` — **manual backprop** MLP (NumPy) → binary classification.
- `change_making_torch.py` — PyTorch MLP (Adam) baseline.

## Install
```bash
pip install numpy pandas torch
```

## Run
```bash
python change_making_numpy.py --samples 3000 --epochs 120 --seed 0
python change_making_torch.py --samples 3000 --epochs 80 --seed 0
```

## Methodology
- **Features:** normalized coin values & gaps, simple ratios (`c3/c2`), and cues inspired by the 6-coin characterizations
  (e.g., whether `c5 ≤ 2*c4`, surrogate for branches appearing in theorems).
- **Split:** 70/15/15 by seed; z-score features on train only.
- **Loss/Arch:** BCE-with-logits; ReLU MLP; L2 & grad clip (NumPy); Adam (Torch).
- **Metric:** Accuracy on a held-out test set.

## Extend
- Predict the 6-coin `+/-` **prefix pattern** or regress the smallest counterexample `v*` (0 if orderly).
- Add **rule baselines** (One-Point Theorem checks) to compare model vs. theoremic criteria.
- Generate **structured families** from the paper and test OOD generalization.

## LLM: ChatGPT 5 Thinking Model

