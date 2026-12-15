# Big Data Course (2026 Fall) – Assignment 3: Explainable Wine Quality Inference

Student ID / Kaggle team: **113701031**
Competition: [nycu-big-data-2026-fall-assignment-3](https://www.kaggle.com/competitions/nycu-big-data-2026-fall-assignment-3)
Metric: Quadratic Weighted Kappa (QWK)

## Results

| Ver. | Description | 5-fold CV QWK | Public LB | Reproduce with |
|---|---|---|---|---|
| v1 | LightGBM regression, Nelder-Mead QWK cut-points | 0.4183 | 0.4392 | `python run_v1.py` |
| v2 | 5 seeds x 5 folds bagging, Nelder-Mead cut-points | 0.4178 | 0.4375 | `python run_v2.py` |
| v3 | Average of LightGBM + RandomForest + Ridge, Nelder-Mead cut-points (exploratory) | 0.4190 | 0.4364 | `python run_v3.py` |
| **v4** | v2 + coordinate-ascent QWK cut-points | **0.4243** | **0.4459** | `python run_v4.py` |
| **v5** | Average of 8 models + coordinate-ascent cut-points | **0.4243** | **0.4459** | `python run_v5.py` |

v4 and v5 are the two final submissions. Every submitted file above (v1-v5) is reproduced bit-for-bit (MD5 checked) by the listed command.
v3 was an exploratory blend; it did not improve the public score and is not part of the final solution.

## Setup

```bash
pip install -r requirements.txt          # tested with Python 3.13
```

Download `train.csv`, `test.csv` and `sample_submission.csv` from the competition's Data tab and place them in `./data/`
(the data is not included in this repository, following the competition rules).

## Usage

```bash
# Kaggle submissions -> ./outputs/submission_113701031_<ver>.csv  (one entry script per submitted version)
python run_v1.py --data ./data --out ./outputs
python run_v2.py --data ./data --out ./outputs
python run_v3.py --data ./data --out ./outputs   # exploratory
python run_v4.py --data ./data --out ./outputs   # FINAL
python run_v5.py --data ./data --out ./outputs   # FINAL, also writes outputs/ensemble_oof.npz

# Every number in Table 1 and every figure of the report (needs outputs/ensemble_oof.npz from the line above)
python asg3_report_figs.py --data ./data --ens ./outputs/ensemble_oof.npz --out ./report_figs
python fig_framework.py                                            # Figure 2a (framework diagram)
python fig4_explain.py                                             # Figures 4a-c (final versions used in the report)

# Appendix A1 experiments (run from the repository root)
python experiments/exp_tree_boost_rf.py tree     # cost-complexity pruned tree, depth-limited trees, bagging
python experiments/exp_tree_boost_rf.py boost    # AdaBoost, sklearn GradientBoosting
python experiments/exp_tree_boost_rf.py rf       # RandomForest grid, ExtraTrees
python experiments/exp_graph_stream.py knnfeat   # kNN-graph neighbour-label features
python experiments/exp_graph_stream.py community # Louvain communities as features
python experiments/exp_graph_stream.py spread    # Label Spreading on a kNN graph
python experiments/exp_graph_stream.py stream    # Hoeffding Adaptive Tree (stream mining)
python experiments/exp_nested_eval.py            # Appendix A2/A5: nested early stopping, cross-fitted cut-points, kNN distance check
```

## Files

| File | Purpose |
|---|---|
| `run_v1.py` ... `run_v5.py` | One entry script per Kaggle submission (v4 and v5 are final) |
| `asg3_pipeline.py` | Shared LightGBM code behind v1 / v2 / v4: EDA figures, QWK cut-points, seed bagging, SHAP figures |
| `asg3_ensemble.py` | Shared 8-model code behind v5 (LightGBM, ordinal LightGBM, XGBoost, CatBoost, RandomForest, HistGB, EBM, Ridge) |
| `run_v3.py` | Self-contained code for the exploratory v3 blend (LightGBM + RandomForest + Ridge) |
| `asg3_report_figs.py` | Reproduces Table 1 and Figures 1, 2b, 3 of the report (and `report_numbers.json`, needed by `fig4_explain.py`) |
| `fig_framework.py` | Draws Figure 2a |
| `fig4_explain.py` | Draws Figures 4a-c (pruned tree, SHAP beeswarm, SHAP waterfall of wine #0) |
| `experiments/` | Additional experiments reported in Appendix A1, A2 and A5 |

v1, v2 and v4 share one code file on purpose: they differ only in seed bagging and the cut-point optimiser,
so keeping one implementation guarantees that each version changes exactly one design element (see the ablation in the report).

## Method in one paragraph

Quality is predicted as a continuous score by shallow, regularised regressors trained with stratified 5-fold CV;
the out-of-fold scores are converted into classes 3-8 with five cut-points chosen to maximise QWK
(Nelder-Mead start, then coordinate ascent). Fixing the cut-point optimiser, which Nelder-Mead had left in a local optimum
that never predicted class 8, was the single largest improvement (+0.0067 public).
Predictions are explained post-hoc with TreeSHAP and cross-checked with an intrinsic 6-leaf cost-complexity-pruned tree,
which reaches 99.3 % of the best CV score using only alcohol and pH.
