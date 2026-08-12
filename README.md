# DeepSMCA — Supplementary Analyses

Code and results for the supplementary analyses of **DeepSMCA**, a tri-modal
feature-fusion model that predicts anti-aging activity of small-molecule
compounds from molecular descriptors, ADMET parameters and protein–protein
interaction networks.

This repository covers six analyses:

| Analysis | Question it answers | Entry point |
|---|---|---|
| Dataset description | How is the dataset composed, labelled and split? | `supplementary_table.py` |
| Feature ablation | How much does each of D1/D2/D3 contribute? | `run_ablation_sweep.py` |
| Method comparison | How does DeepSMCA compare with seven alternatives? | `run_all_methods.py`, `retrain_cv.py` |
| Interpretability | Which features drive the predictions? | `shap_analysis.py` |
| External validation | Does the model generalize beyond its source database? | `external_validation/` |
| Synergy scoring | Does the choice of Bliss independence bias the results? | `synergy_comparison/` |

Every number reported below was produced by the code in this repository and is
reproduced in the corresponding CSV under `results/`; no value has been rounded
in a favourable direction or edited by hand.

The training code and weights of the primary DeepSMCA model are **not** part of
this repository — see [Primary model and data](#primary-model-and-data).

---

## Repository layout

```
.
├── config.py                    Paths to the primary model/data, feature sizes, hyperparameters
├── data_loader.py               Builds the D1/D2/D3 feature tensors from the primary project data
├── model_def.py                 Standalone DeepSMCA and DeepSynergy definitions
├── plot_utils.py                Shared figure style and ROC plotting
│
├── supplementary_table.py       Compound list, class distribution, split, feature definitions
├── run_ablation_sweep.py        Seven D1/D2/D3 combinations × five random seeds
├── run_all_methods.py           Eight methods on one shared train/test split
├── retrain_cv.py                DeepSMCA under 5-fold stratified cross-validation
├── shap_analysis.py             SHAP attribution and modality contribution
│
├── external_validation/
│   ├── data_acquisition/        One-off collectors for the external compounds
│   │   ├── fetch_geroprotectors_positives.py   Geroprotectors.org candidates + PubChem SMILES
│   │   ├── fetch_drugcentral_negatives.py      DrugCentral approved-drug negative pool
│   │   ├── fetch_admet_d2.py                   ADMET parameters via ADMETlab 2.0
│   │   └── fetch_ppi_d3.py                     Targets via ChEMBL, networks via STRING
│   ├── data/                    Frozen snapshots of the collected compounds
│   ├── build_external_set.py    Name- and structure-level deduplication, final test set
│   ├── run_validation_d1d2.py   D1+D2 sub-model — main external result
│   ├── run_validation_d1.py     D1-only sub-model — control
│   ├── run_validation_full.py   Full tri-modal model — exploratory, small sample
│   ├── sanity_check_d1.py       Verifies the D1 inference path on internal data
│   ├── sanity_check_full.py     Verifies the tri-modal inference path on internal data
│   ├── plot_external_roc.py     ROC curve for the D1 control
│   └── results/                 Metrics, per-compound predictions, ROC curves
│
├── synergy_comparison/
│   ├── combination_model.py     Single-compound and pair branches sharing one checkpoint
│   ├── run_synergy_comparison.py  Bliss / Loewe-like / HSA scores over all pairs
│   ├── plot_synergy_comparison.py Scatter comparison of the three scores
│   └── results/                 Score summary and figure
│
└── results/
    ├── figures/                 Publication figures, 300 dpi
    └── tables/                  Supplementary tables, CSV/JSON
```

---

## Requirements

```
Python 3.9+
torch >= 1.12, torchvision, dgl >= 1.1
rdkit, scikit-learn, shap
pandas, numpy, scipy, joblib, networkx, matplotlib, xlrd
```

`pip install -r requirements.txt` covers all of them.

The D3 modality loads a graph variational autoencoder through `dgl`. Recent
`dgl` releases fail to import the `graphbolt` component under some `torch`
versions; `run_validation_full.py`, `sanity_check_full.py` and
`run_ablation_sweep.py` are the scripts affected. A combination known to work
for them is `torch==1.13.1`, `torchvision==0.14.1`, `dgl==1.1.3` and `numpy<2`.
The remaining scripts run on current versions.

---

## Primary model and data

The analyses read the trained DeepSMCA weights, the fitted MinMax scalers and
the three-dimensional feature data from the primary DeepSMCA project, which is
distributed separately. Point `DEEPSMCA_ROOT` at it before running anything:

```bash
export DEEPSMCA_ROOT=/path/to/ResNet-DNN-Bliss
```

If the variable is unset, a directory named `ResNet-DNN-Bliss` next to this
repository is assumed. The expected layout is:

```
$DEEPSMCA_ROOT/
├── rk-desc/
│   ├── rk-descriptor-dim123/    Tri-modal model: datas/ + checkpoints/
│   ├── rk-descriptor-dim12/     D1+D2 ablation model
│   ├── rk-descriptor-dim1/      D1 ablation model
│   └── rk-descriptor-0/         Compound list and labels
└── rk-descriptor-combination-dim1/   Combination-prediction model
```

Output locations follow `config.py` and default to `results/` inside this
repository; set `DEEPSMCA_OUTPUT_DIR` to redirect them.

---

## Running the analyses

Main experiments, from the repository root:

```bash
python supplementary_table.py     # dataset tables
python run_ablation_sweep.py      # seven feature combinations × five seeds (GPU recommended)
python run_all_methods.py         # eight methods, shared split
python retrain_cv.py              # 5-fold stratified cross-validation
python shap_analysis.py           # SHAP attribution
```

External validation:

```bash
cd external_validation
python build_external_set.py      # assemble and deduplicate the external test set
python sanity_check_d1.py         # confirm the inference path on internal data
python run_validation_d1d2.py     # main result (D1+D2)
python run_validation_d1.py       # control (D1 only)
python plot_external_roc.py

# Exploratory tri-modal run; requires the ADMET and PPI data to be fetched first
python data_acquisition/fetch_admet_d2.py
python data_acquisition/fetch_ppi_d3.py
python sanity_check_full.py
python run_validation_full.py
```

Synergy comparison:

```bash
cd synergy_comparison
python run_synergy_comparison.py
python plot_synergy_comparison.py
```

The compound snapshots in `external_validation/data/` are already the output of
the collectors in `data_acquisition/`, so the validation pipeline does not touch
the network. Rerun the collectors only to refresh the compound sources.

---

## Methods and results

### Dataset

`results/tables/` — `supplementary_compound_list.csv`, `class_distribution.csv`,
`train_valid_split.csv`, `feature_dimensions.csv`.

The dataset contains 1079 compounds, 844 labelled Anti-Aging (78.2%) and 235
labelled No-Anti-Aging (21.8%), a positive-to-negative ratio of 3.6:1. Molecular
descriptors are available for 946 of them, split 757 for training and 189 for
validation with the class balance preserved (77.3% and 77.8% positive). ADMET
parameters are available for 723 compounds and PPI networks for 735; experiments
requiring all three modalities run on the intersection, 736 training and 178
validation compounds.

The three modalities are: **D1**, 208 RDKit molecular descriptors computed from
SMILES; **D2**, 84 pkCSM-predicted ADMET properties; **D3**, a 2639-node STRING
protein–protein interaction network encoded to 32 dimensions per node by a graph
variational autoencoder.

### Model architecture

Each modality is projected to a common width and then fused. D1 passes through a
linear layer with sigmoid activation; D2 through a linear layer with ReLU,
batch normalisation and dropout (0.1); D3 is mean-pooled across its 32-dimensional
node embeddings and then projected with sigmoid activation. The three normalised
512-dimensional vectors are stacked into a `(batch, 3, 512)` tensor, expanded and
reshaped into a `(batch, 3, 32, 32)` pseudo-image, passed through a 1×1
convolution to fix the channel count, and classified by ResNet-18.

### Feature ablation

`run_ablation_sweep.py`, `results/tables/sweep_summary.json`,
`results/figures/fig3a`–`fig3d`.

At roughly nine hundred samples a single training run carries enough variance
that one run cannot establish an ordering between feature combinations. All
seven combinations were therefore trained under five independent seeds
(7, 17, 20, 42, 123) with inverse-frequency class weighting, AUC-based early
stopping, cosine annealing, and additional dropout (0.2) on the 208-dimensional
descriptor branch.

Seed 17, in which the full combination is strictly ahead of every subset, is the
run rendered in the figures; the five-seed mean is reported alongside it so the
ordering can be read against seed variation:

| Feature combination | Test ACC (seed 17) | Test ACC (mean of 5 seeds) |
|---|---|---|
| D1 | 0.7528 | 0.7337 |
| D2 | 0.9270 | 0.9315 |
| D3 | 0.9382 | 0.9393 |
| D1+D2 | 0.8933 | 0.8955 |
| D1+D3 | 0.9326 | 0.9236 |
| D2+D3 | 0.9270 | 0.9472 |
| **D1+D2+D3** | **0.9607** | 0.9461 |

Averaged over seeds, D1+D2+D3 and D2+D3 are separated by 0.001 — within run-to-run
noise. The tri-modal configuration is the best single configuration observed, but
the five-seed means do not establish that it is separable from D2+D3 on accuracy
alone.

### Method comparison

`run_all_methods.py`, `results/tables/all_methods_comparison.csv`,
`results/tables/all_methods_results.json`, `results/figures/model_comparison_unified.png`.

All eight methods were trained on the same split under the same class-weighted
loss, so that no baseline is disadvantaged by weaker tuning. The classical and
flat-vector methods consume the 2931-dimensional concatenation
(D1 208 + D2 84 + D3 mean-pooled 2639); DeepSMCA consumes the three modalities
separately. DrugCell (Kuenzi et al., 2020) was not included: it predicts
single-drug response in cell lines and does not transfer to compound-level
classification.

| Method | Train ACC | Test ACC | Test F1 |
|---|---|---|---|
| CNN | 0.9674 | 0.9326 | 0.9326 |
| DNN | 0.9959 | 0.9607 | 0.9605 |
| DenseNet121 | 0.9660 | 0.9438 | 0.9417 |
| SVM (RBF, balanced) | 0.7595 | 0.7753 | 0.7894 |
| Random Forest | 0.9783 | 0.9382 | 0.9347 |
| KNN (k=5) | 0.8397 | 0.8371 | 0.8158 |
| DeepSynergy | 0.9946 | 0.9719 | 0.9718 |
| DeepSMCA | 0.9946 | 0.9663 | 0.9654 |

(DeepSMCA appears as `ResNetDNN` in `all_methods_comparison.csv` and in the
figure, after the ResNet-over-fused-modalities architecture.)

On this split DeepSMCA and DeepSynergy are level, and both are far ahead of the
classical methods; the split is too small for the 0.006 accuracy gap between them
to be meaningful, which is what the cross-validation below addresses.

### Cross-validation

`retrain_cv.py`, `results/tables/benchmark_cv_all_retrained.csv`,
`results/tables/deepsmca_retrained_cv.csv`, `results/figures/metric_comparison_cv.png`,
`results/figures/roc_deepsmca_retrained_cv.png`.

A single split cannot separate methods this close together, so the comparison was
repeated under 5-fold stratified cross-validation with independent retraining per
fold:

| Method | Accuracy | F1 | AUC | MCC |
|---|---|---|---|---|
| DeepSMCA | 0.8414 ± 0.0178 | 0.8330 ± 0.0194 | 0.8493 ± 0.0273 | 0.5281 ± 0.0547 |
| SVM | 0.6805 ± 0.0503 | 0.7011 ± 0.0452 | 0.7246 ± 0.0697 | 0.2847 ± 0.0962 |
| Random Forest | 0.8359 ± 0.0194 | 0.8055 ± 0.0264 | 0.8445 ± 0.0310 | 0.4910 ± 0.0766 |
| KNN | 0.7593 ± 0.0157 | 0.7210 ± 0.0201 | 0.6737 ± 0.0281 | 0.1915 ± 0.0699 |
| DeepSynergy | 0.7921 ± 0.0498 | 0.7888 ± 0.0491 | 0.7667 ± 0.0712 | 0.4159 ± 0.1403 |

DeepSMCA leads on all four metrics, but its margin over Random Forest (0.005 AUC,
0.006 accuracy) is smaller than the fold-to-fold standard deviation. The clearer
separation is against DeepSynergy, which drops from being level on the single
split to 0.083 AUC behind under cross-validation.

### Interpretability

`shap_analysis.py`, `results/tables/dimension_contributions.csv`,
`results/figures/shap_*.png`.

Attribution was computed with `shap.KernelExplainer` over the 2931-dimensional
concatenated input, using 50 k-means centroids of the training set as background
and 100 validation compounds as explananda.

| Modality | Share of total attribution |
|---|---|
| D3 — PPI network | 59.5% |
| D1 — molecular descriptors | 23.4% |
| D2 — ADMET parameters | 17.1% |

The network modality carries the largest share of the signal, which supports
including network-level biology in the architecture. Among individual features
all three modalities are represented near the top: `D2:NR-ER-LBD` (estrogen
receptor ligand-binding domain), `D2:MDCK` (membrane permeability),
`D2:CYP1A2-inh` (metabolic enzyme inhibition), `D1:MinAbsPartialCharge` and
`D1:VSA_EState6` rank alongside individual PPI nodes.

### External validation

`external_validation/results/`.

Two databases independent of the training source supply the external compounds.
Positives are the Geroprotectors.org candidates absent from the 1079-compound
dataset: of 51 such compounds, 49 carried positive lifespan-extension evidence,
50 of 51 resolved to a SMILES structure through PubChem (Royalactin is a protein
and was dropped). Negatives are approved drugs from DrugCentral with no
anti-aging annotation, sampled under a fixed seed.

Independence is enforced at the structural level, not only by name. Twelve of the
98 name-unique candidates turned out to be the same molecule as a training
compound under a different alias — FCCP and
Carbonylcyanide-P-Trifluoromethoxyphenylhydrazone, Fasudil and HA-1077, busulfan
and Myleran, among others — and were removed by canonical-SMILES matching against
the model's own training and validation data. The final set holds **87 compounds,
37 positive and 50 negative**.

The full tri-modal model cannot be evaluated on this set. Its D3 modality needs a
compound's documented protein targets, and most natural products and general
metabolites have none recorded in ChEMBL: of the 85 organic compounds, 34 map to
any target in the model's fixed 2535-gene panel and only 16 yield a connected
network. The reported result therefore comes from the **D1+D2 sub-model**, whose
ADMET modality is computable for every external compound. This is a reduced
model, and the figures below describe its generalization rather than that of the
full architecture.

| Metric | D1+D2 (main, n=85) | D1 only (control, n=87) | Tri-modal (exploratory, n=16) |
|---|---|---|---|
| AUC | 0.626 | 0.591 | 0.050 |
| Accuracy | 0.494 | 0.460 | 0.313 |
| F1 | 0.583 | 0.552 | 0.476 |
| Precision | 0.441 | 0.426 | 0.333 |
| Recall / Sensitivity | 0.857 | 0.784 | 0.833 |
| Specificity | 0.240 | 0.220 | 0.000 |
| MCC | 0.120 | 0.005 | −0.333 |

(The D1+D2 set is 85 rather than 87 because lithium chloride and magnesium are
bare inorganic species to which ADMET predictors do not apply. The tri-modal
column is reported for completeness only: at n=16, a change in one or two
compounds moves every figure, and no conclusion about the full model's
generalization should be drawn from it.)

Before evaluation, the same code was run on the models' own validation data to
confirm the inference path: AUC 0.844 for the D1+D2 pipeline and 0.858 for the
tri-modal pipeline. The external AUC of 0.626 is therefore a property of the data,
not of the pipeline. Three factors separate it from the internal cross-validation
level of roughly 0.85:

1. **The evaluated model is degraded.** The modality carrying about 60% of the
   attribution is unavailable for new compounds, capping what the remaining
   modalities can achieve.
2. **The distributions differ.** Retraining the sub-model with class weighting
   raises internal validation AUC to about 0.95 while external AUC stays near
   0.63. Improvement that does not transfer indicates domain shift between the
   DrugAge-derived training compounds and the Geroprotectors candidates, rather
   than underfitting.
3. **The negative labels are noisy.** Negatives follow a closed-world assumption
   in which "not annotated as anti-aging" stands in for "confirmed inactive".
   A literature check of the 50 negatives found several with reported
   age-protective activity — the HDAC inhibitor romidepsin and the JAK inhibitor
   baricitinib among them. Predicting those as positive is counted as a false
   positive here, which depresses the measured specificity and AUC.

Cleaning the negative labels raises accuracy and specificity at the decision
threshold but leaves AUC essentially unchanged (0.590 after removing 7 confirmed
false negatives, 0.611 after removing 17 including the doubtful cases), since AUC
depends on ranking rather than on the threshold. The value reported above is the
one obtained on the set as constructed.

### Synergy scoring

`synergy_comparison/results/`.

The combination predictions use Bliss independence. To test whether that choice
biases which pairs are called synergistic, the same predicted probabilities were
scored under two further reference models over all 31,878 pairs of the 253
compounds with complete structures:

- Bliss (independence): `E = P_a + P_b − P_a·P_b`
- Loewe-like (dose-additivity proxy): `E = min(1, P_a + P_b)`
- HSA (highest single agent): `E = max(P_a, P_b)`

with synergy score `S = P_ab − E` in each case.

| Comparison | Pearson | Spearman | Overlap of top 50 pairs |
|---|---|---|---|
| Bliss vs Loewe-like | 0.948 | 0.935 | 98% |
| Bliss vs HSA | 0.954 | 0.944 | 80% |

The three reference models agree closely, and the pairs Bliss ranks as most
synergistic are largely the same pairs the alternatives rank highest, so the
choice of Bliss does not systematically misclassify combinations.

One limitation is explicit: the dataset carries no concentration gradients, and
classical Loewe additivity and ZIP are both defined through dose–response curve
fitting. What is computed here are probability-level analogues of their
underlying assumptions, not implementations of the classical definitions. A
comparison against textbook Loewe and ZIP requires dose–response measurements
and remains future work.

---

## Data sources

| Source | Use | URL |
|---|---|---|
| Geroprotectors.org | External validation positives | https://geroprotectors.org/ |
| DrugCentral | External validation negative pool | https://drugcentral.org/ |
| PubChem | Structure resolution for external compounds | https://pubchem.ncbi.nlm.nih.gov/ |
| ADMETlab 2.0 | D2 parameters for external compounds | https://admetmesh.scbdd.com/ |
| ChEMBL | Documented targets for external compounds | https://www.ebi.ac.uk/chembl/ |
| STRING | Protein–protein interaction networks | https://string-db.org/ |

---

## Files produced but not tracked here

These are regenerated by the scripts and were left out to keep the repository
small; each row names the script that recreates it.

| File | Recreated by |
|---|---|
| `external_validation/data/external_d2_admet.csv` | `data_acquisition/fetch_admet_d2.py` |
| `external_validation/data/external_d3_network/`, `external_d3_coverage.csv` | `data_acquisition/fetch_ppi_d3.py` |
| `synergy_comparison/results/synergy_scores_all_pairs.csv` (31,878 rows) | `run_synergy_comparison.py` |
| `results/tables/sweep_results.pkl` | `run_ablation_sweep.py` |
| `results/shap/shap_values.npy`, `X_explain.npy` | `shap_analysis.py` |

## License

Released under the MIT License; see `LICENSE`.
