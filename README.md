# Big Data Course (2026 Fall) – Assignment 3: Explainable Wine Quality Inference

Student ID / Kaggle team: **113701031**
Competition: [nycu-big-data-2026-fall-assignment-3](https://www.kaggle.com/competitions/nycu-big-data-2026-fall-assignment-3)
Metric: Quadratic Weighted Kappa (QWK)

## Kaggle submissions

Each submitted version has its own entry script. **v4 and v5 are the two final submissions.**

| Ver. | Script | Method | 5-fold CV QWK* | Public LB |
|---|---|---|---|---|
| v1 | `run_v1.py` | LightGBM regression + Nelder-Mead QWK cut-points | 0.4183 | 0.4392 |
| v2 | `run_v2.py` | LightGBM, 5 seeds x 5 folds bagging + Nelder-Mead cut-points | 0.4178 | 0.4375 |
| v3 | `run_v3.py` | Average of LightGBM + RandomForest + Ridge + Nelder-Mead cut-points (exploratory, not final) | 0.4190 | 0.4364 |
| **v4** | `run_v4.py` | LightGBM, 5 seeds x 5 folds bagging + coordinate-ascent QWK cut-points | **0.4243** | **0.4459** |
| **v5** | `run_v5.py` | Average of 8 models + coordinate-ascent QWK cut-points | **0.4243** | **0.4459** |

Every submitted file (v1-v5) is reproduced bit-for-bit (MD5 checked) by its script.

\* Cut-points are fitted and scored on the same out-of-fold predictions, so these CV values are slightly optimistic.
With cross-fitted cut-points the 8-model average scores 0.4220; a fully nested check of single-seed LightGBM gives 0.4183 (report, Section A5; `experiments/exp_nested_eval.py`, `experiments/exp_full_nested.py`).
Leaderboard scores are not affected: test labels are never used.

## Setup

```bash
pip install -r requirements.txt          # tested with Python 3.13
```

Download `train.csv`, `test.csv` and `sample_submission.csv` from the competition's Data tab and place them in `./data/`.
The data is not included in this repository, following the competition rules.

## How to run (from the repository root)

```bash
# 1. Kaggle submissions -> ./outputs/submission_113701031_<ver>.csv
python run_v1.py --data ./data --out ./outputs
python run_v2.py --data ./data --out ./outputs
python run_v3.py --data ./data --out ./outputs
python run_v4.py --data ./data --out ./outputs      # final
python run_v5.py --data ./data --out ./outputs      # final; also writes outputs/ensemble_oof.npz

# 2. Report tables and figures -> ./report_figs  (run after step 1)
python asg3_report_figs.py --data ./data --ens ./outputs/ensemble_oof.npz --out ./report_figs
python fig_framework.py
python fig4_explain.py                              # Figures 4a-d

# 3. Additional experiments (report Section A: Additional Experiments & Analysis)
python experiments/exp_tree_boost_rf.py tree        # cost-complexity pruned tree, depth-limited trees, bagging
python experiments/exp_tree_boost_rf.py boost       # AdaBoost, sklearn GradientBoosting
python experiments/exp_tree_boost_rf.py rf          # RandomForest grid, ExtraTrees
python experiments/exp_graph_stream.py knnfeat      # kNN-graph neighbour-label features
python experiments/exp_graph_stream.py community    # Louvain communities as features
python experiments/exp_graph_stream.py spread       # Label Spreading on a kNN graph
python experiments/exp_graph_stream.py stream       # Hoeffding Adaptive Tree (stream mining)
python experiments/exp_nested_eval.py               # nested early stopping, cross-fitted cut-points, member contributions (run after step 2)
python experiments/exp_full_nested.py               # fully nested evaluation: models, early stopping and cut-points never see the scored fold
```

## Files

| File | Purpose |
|---|---|
| `run_v1.py` | Creates submission v1 (calls `asg3_pipeline.py` with `--final v1`) |
| `run_v2.py` | Creates submission v2 (calls `asg3_pipeline.py` with `--final v2`) |
| `run_v3.py` | Creates submission v3; self-contained code for the LightGBM + RandomForest + Ridge blend |
| `run_v4.py` | Creates final submission v4 (calls `asg3_pipeline.py` with `--final v4`) |
| `run_v5.py` | Creates final submission v5 (calls `asg3_ensemble.py`) |
| `asg3_pipeline.py` | Shared LightGBM code behind v1, v2 and v4: QWK cut-points, seed bagging, EDA and SHAP figures |
| `asg3_ensemble.py` | Shared code behind v5: LightGBM, ordinal LightGBM, XGBoost, CatBoost, RandomForest, HistGB, EBM, Ridge |
| `asg3_report_figs.py` | Report Table 1 (OOF-fitted and cross-fitted QWK) and Figures 1, 2b, 3; writes `report_numbers.json` |
| `fig_framework.py` | Report Figure 2a (framework diagram) |
| `fig4_explain.py` | Report Figures 4a-d (pruned tree, SHAP beeswarm, waterfalls of the two case studies) |
| `experiments/exp_tree_boost_rf.py` | Section A1: pruned / depth-limited trees, bagging, AdaBoost, GradientBoosting, RandomForest, ExtraTrees |
| `experiments/exp_graph_stream.py` | Section A1: kNN-graph features, Louvain communities, Label Spreading, Hoeffding tree |
| `experiments/exp_full_nested.py` | Section A5 (iii): fully nested evaluation of LightGBM (both cut-point optimisers) and the pruned tree |
| `experiments/exp_nested_eval.py` | Section A2, A5, A6: nested early stopping, cross-fitted cut-points, member contributions, kNN distance check |
| `requirements.txt` | Exact package versions |

v1, v2 and v4 share one code file on purpose: they differ only in seed bagging and the cut-point optimiser,
so one implementation guarantees that each version changes exactly one design element (see the ablation in the report).

## Report items and the code that produces them

| Report item | Produced by |
|---|---|
| Figure 1 (data overview), Table 1 (ablation), Figure 2b (trade-off), Figure 3 (cut-points) | `asg3_report_figs.py` |
| Figure 2a (framework) | `fig_framework.py` |
| Figures 4a-d (pruned tree, SHAP, both case studies of Question 4) | `fig4_explain.py` |
| Section A1 | `experiments/exp_tree_boost_rf.py`, `experiments/exp_graph_stream.py`, `asg3_ensemble.py` |
| Table 1 cross-fitted column (tree row), Section A2, A5 and A6 | `experiments/exp_nested_eval.py` |
| Section A4 (submissions) | `run_v1.py` ... `run_v5.py` |

## Method in one paragraph

Quality is predicted as a continuous score by regularised regressors trained with stratified 5-fold CV;
the out-of-fold scores are converted into classes 3-8 with five cut-points chosen to maximise QWK
(Nelder-Mead start, then coordinate ascent). Fixing the cut-point optimiser, which Nelder-Mead had left in a local optimum
that never predicted class 8, was the single largest improvement (+0.0067 public).
Predictions are explained post-hoc with TreeSHAP on the LightGBM member and cross-checked with an intrinsic 6-leaf
cost-complexity-pruned tree, which reaches 99.2 % of the best CV score using only alcohol and pH.
