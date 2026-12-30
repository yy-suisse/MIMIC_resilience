# Resilience score on the BERT and JEPA maps (MIMIC-IV)

Goal: find points that look like patients who get disease X, but who do not get it. Rules: HERO plan (`claude/hero_resilience_plan.md`, claude.ai project "Mimic Jepa"); disease rules from the MIMIC pilot. Settings: `config\resilience_config.yaml`. Results below: 2026-11-24.

## Pipeline

| Step | Script | What it does | Output (`D:\MIMIC\trajectory_out\resilience`) |
| --- | --- | --- | --- |
| R1 | `build_points.py` | one point per admission or ED visit end | `points.parquet` |
| R2 | `embed_points.py` | one vector per point and map | `embeddings\<name>\<map>.npy` |
| R3 | `build_labels.py` | status of every point per disease and horizon | `labels.parquet`, `label_counts.csv`, `times.parquet` |
| R4 | `score.py` | neighbours, score r, gate, list | `scores\<name>\<map>\`, `scores\metrics_all.csv` |
| R5 | `compare_maps.py` | neighbour and candidate overlap between maps | `scores\compare_maps.csv` |
| R6 | `order_check.py` | risk order P > T > U around the anchors, centred maps | `order_check\<name>\<map>\`, `order_check\order_all.csv` |
| R7 | `ppv_order.py` | does PPV rise with r, and is the top 5 % of r the densest interval? | `ppv_order\<name>\<map>\`, `ppv_order\ppv_order_all.csv` |
| R8 | `ppv_curve.py` | PPV and recall in the top n % of r, n = 1–20, for any horizon H | `ppv_curve\<name>\<map>\` |

R2 and R3 are independent: the vectors never see a label.

## R1 Points

- **Point** = a patient's history up to a **landmark T** = the end of an admission (`H…`, with the ED visit that led to it) or of an ED visit without admission (`E…`). All episodes, the first one included; outpatient days are not points.
- T = the day of the episode's last token (age_days), as in JEPA training.
- **h** = admissions and ED visits ended before this one started; h = 0 = new point.
- 767,911 points; split by patient 60 / 20 / 20 (train / val / test), as for BERT and JEPA.

## R2 Maps

| Map | Encoder and input | Distance |
| --- | --- | --- |
| BERT D1, D2, D3 | BERT before JEPA; gender + recent window (BERT never saw a history block) | cosine |
| JEPA Dk c, no history | JEPA student; gender + recent window (history removed at test time) | cosine |
| JEPA Dk c | JEPA student; gender + history + recent window (as in training) | cosine |
| JEPA Dk ŷ | Z(c, Δ = 0, L = 365): expected embedding of the next year | cosine |
| JEPA Dk concat hist c | option A: [history mean ; recent per-day mean], each half unit length (512) | cosine |
| JEPA Dk concat hist ŷ | MLP Z on [c, no-history flag, f(Δ), f(L)] | cosine |
| JEPA Dk Z transformer c | option B: mean of the context tokens (256), as base | cosine |
| JEPA Dk Z transformer ŷ | cross-attention Z: one query (Δ = 0, L = 365) reads every context token | cosine |
| JEPA Dk hist Z dx ŷ, dx query | diagnosis predictor Z2 on the frozen hist_z run (`--dx-run`): expected embedding of the new diagnoses of (T, T + H], and Z2's final query; reference = the train half Z2 never saw | cosine |
| bag of codes | concepts of the JEPA context (history + recent), log counts × idf, SVD 256 | cosine |
| demographics | age, sex, log(1 + h), standardised | euclidean |
| random | random vectors (sanity check) | cosine |

- Context: built by `jepa_data.context_at`, the training rule. Recent window = the 30 days up to T, capped at 512 / 800 / 1,000 tokens (D1 / D2 / D3); history = past diagnoses, drugs and procedures, each once at its last mention, at most 128.
- The recent window is token for token the same in BERT, JEPA without history and JEPA with history.
- Vector = mean of the encoder's outputs over the context tokens (gender excluded); stored as float16.
- The variant (`base`, `concat_hist`, `z_transformer`) is read from the JEPA run's `config.json` and recorded in `info.json`; the context is pooled and Z is run exactly as in training (`context_inputs`, `run_predictor`, `map_vector` of `jepa_model.py`). Spec of the variants: `jepa\README.md`, section Variants.
- concat hist map: cosine on the two unit halves = ½ (cos of the history halves + cos of the recent halves); a point without history keeps a zero history half (with `--no-history`: only the recent half counts).

## R3 Labels

Time in days since birth. Horizon window = (T + g, T + g + H], with g = 0 and H = 365 days (H = 180 also computed).

| Status (first that applies) | Condition | Own label y |
| --- | --- | --- |
| prevalent | o ≤ T | – |
| excluded | T2D: type 1 code by T + g + H | – |
| confirmed_in_gap | T < o ≤ T + g | – |
| positive | T + g < o ≤ T + g + H | 1 |
| death | d ≤ T + g + H, no X | – |
| no_followup | v < T + g + H, no X | – |
| tested_abnormal | tests in (T, T + g + H], at least one abnormal | 0 |
| tested_negative | tests in the window, all normal | 0 |
| untested | no test in the window | 0 |

- o: first onset of X (earliest of code, lab rule, X-specific drug); d: death day; v: last visit day (admission, ED visit or outpatient day in `omr`; isolated labs do not count); T: landmark day; g: gap; H: horizon.

| Disease | Onset rule | Test; abnormal |
| --- | --- | --- |
| T2D | ICD E11 / 250.x0, 250.x2; HbA1c ≥ 6.5 %; non-insulin antidiabetic (home meds, prescriptions) | HbA1c; ≥ 5.7 % |
| CKD | ICD N18 / 585; eGFR (CKD-EPI 2021) < 60 on consecutive values over ≥ 90 days | eGFR; < 60 |
| AKI | ICD N17 / 584; KDIGO: creatinine +0.3 mg/dL within 48 h, or ≥ 1.5 × the lowest of 7 days | ≥ 2 creatinine values; > 1.2 mg/dL |
| Sepsis | ICD A40–A41 / R65.2 / 038 / 995.91–92 / 785.52; simplified Adult Sepsis Event (blood culture + ≥ 4 antibiotic days + one organ dysfunction within 48 h) | blood culture; organism grown |


**Code-rule diseases** (2026-12-04, `rule: codes` in the config): onset = a code, or a drug used for X alone; a lab value alone is never an onset (a high troponin is not always an infarction). Test = the lab items of `lab_tests`, abnormal above or below a cut-off; `null_normal` = a result without a number (troponin "<0.01") is a normal test.

| Disease | Codes ICD-10 / ICD-9 | Onset drugs | Test (itemid); abnormal |
| --- | --- | --- | --- |
| Heart failure `hf` | I50, I11.0, I13.0/2 / 428, 402.x1, 404.x1/x3 | sacubitril | NT-proBNP (50963); > 300 pg/mL |
| Chronic liver disease `liver` | K70, K74, K72.1, K76.6 / 571.0–571.3, 571.5–571.6, 572.3 | – | AST (50878) > 40, ALT (50861) > 40 IU/L, bilirubin (50885) > 1.5 mg/dL |
| Acute MI `mi` | I21, I22 / 410 | – | troponin T (51003); > 0.01 ng/mL, "<0.01" normal |
| VTE `vte` | I26, I82.4, I82.62 / 415.1, 453.40–42, 453.82 | – | D-dimer (50915, 51196); > 500 ng/mL |
| Acute pancreatitis `pancreatitis` | K85 / 577.0 | – | lipase (50956); > 180 IU/L |
| Atrial fibrillation `af` | I48 / 427.31–32 | – | none (no ECG in hosp) |

- Without a test, every point with follow-up and no X is untested: the order check has only P and U.
- Why these: diagnosed in hospital (acute events or decompensations), with and without a test, risk factors visible in the history; fixed before any result (a panel for the disease-agnostic claim). Check `label_counts.csv`: about 300 positive patients in val or more (pancreatitis may be short).
- Left out: hypothyroidism, COPD, dementia. MIMIC has diagnosis codes for admissions and ED visits only (omr has no diagnoses), so the first code of a disease diagnosed by the GP is mostly an old disease written down as a comorbidity, not an onset. T2D has the same weakness (AUROC about 0.63).
- Tests done on almost everyone (troponin, liver panel, as creatinine for AKI) leave few untested patients: the order check keeps a pair only with at least 30 pool patients per group (`tested_share`, `pairs` in `order_all.csv`).
- Both tokenizations use the same config: codes, itemids and drugs come from the raw tables and `events_parts` (shared by `out_code` and `out_label`), never from the tokens, so the labels do not depend on the token key. The points are built per folder (`p` and `episode` index that folder's arrays); compare the two `points.parquet` before comparing code and label maps (command below).

- A code takes the start day of its visit; labs by collection time; drugs by start time.
- To confirm with the clinician: the abnormal thresholds, the T2D drug list, the AKI threshold, and every cut-off and drug list of the code-rule diseases (NT-proBNP 300 or 125, the D-dimer units).

## R4 Resilience score

**Neighbours**: for each point, its K = 100 nearest **train** points of **other** patients, each other patient once (its nearest point). Searched once per map, reused for every disease.

```math
r_i = \frac{\#\{j \in N(i) : s_j = \text{positive}\}}{\#\{j \in N(i) : s_j \in \{\text{positive, tested abnormal, tested negative, untested}\}\}}
```

- r_i: resilience (neighbour) score of point i
- N(i): the K = 100 neighbours of point i
- s_j: status of neighbour j for disease X and horizon H
- Neighbours with status death, no follow-up, prevalent, excluded or gap are not counted. Fewer than n_min = 20 counted neighbours: no score, the point gets π.

**Patient weight and prevalence**

```math
w_i = \frac{1}{m_{p(i)}}, \qquad \pi = \frac{\sum_{i \in \text{train}} w_i\, y_i}{\sum_{i \in \text{train}} w_i}
```

- p(i): patient of point i; m_p: number of evaluated points of patient p in the set
- y_i: own label of point i (1 positive; 0 tested abnormal, tested negative, untested)
- π: prevalence among train points with a known outcome, each patient counted once

**List**: candidates = top q of r with own status tested abnormal, tested negative or untested; q = 5 % or 10 %.

**Reference fold** (diagnosis maps of Z2, or `--reference-fold` for any map): the reference and π use only the train patients with p % 2 = fold (p = patient index in the split). Z2 was trained on the other half, so no reference point is embedded by a Z2 that saw its future. The train rows of the metrics become `train_ref` (reference half) and `train_fit` (half Z2 was trained on: their gap is the leakage check of Z2); column `reference_fold` (−1 = whole train split). To compare a map with Z2's maps on the same reference: `score.py --embedding JEPA_D3_hist_z --map c --reference-fold 1` → folder `c_ref1`.

## Evaluation

Evaluated points: own label y known (positive, tested abnormal, tested negative, untested). Splits: val chooses, test is reported once, train is the leakage check.

**AUROC** (patient-weighted, ties counted half):

```math
\text{AUROC} = \frac{\sum_{i:\,y_i = 1}\ \sum_{j:\,y_j = 0} w_i\, w_j \left(\mathbb{1}[r_i > r_j] + \tfrac{1}{2}\,\mathbb{1}[r_i = r_j]\right)}{\left(\sum_{i:\,y_i = 1} w_i\right)\left(\sum_{j:\,y_j = 0} w_j\right)}
```

- i: a positive point; j: a negative point; w: patient weights; 𝟙[·]: 1 if true, else 0
- the probability that a random positive is ranked above a random negative; random scores give 0.5
- computed in one pass after sorting by r; equal to scikit-learn `roc_auc_score(..., sample_weight=w)`

**Positive rate in the top q** (the gate for the list):

```math
\text{PPV}_q = \frac{\sum_{i \in \text{top } q} w_i\, y_i}{\sum_{i \in \text{top } q} w_i}, \qquad \text{lift}_q = \frac{\text{PPV}_q}{\pi}
```

- top q: the points with the highest r covering a share q of the total weight (ties at random)

**95 % intervals**: 200 resamples of patients (a patient drawn m times has its weights × m).

## Results (validation, H = 365, 2026-11-24)

Val: AKI 49,555 points (18,176 patients), CKD 55,884 (17,796), sepsis 61,600 (19,293), T2D 49,736 (15,766).

**AUROC (95 % interval)**, best in bold:

| Map | History | AKI | CKD | Sepsis | T2D |
| --- | --- | --- | --- | --- | --- |
| BERT D1 | – | 0.769 (0.76–0.78) | 0.762 (0.75–0.77) | 0.798 (0.79–0.81) | 0.618 (0.60–0.63) |
| BERT D2 | – | 0.779 (0.77–0.79) | 0.793 (0.78–0.80) | **0.808 (0.80–0.82)** | **0.644 (0.63–0.66)** |
| BERT D3 | – | 0.775 (0.77–0.78) | 0.800 (0.79–0.81) | 0.802 (0.79–0.81) | 0.634 (0.62–0.65) |
| JEPA D1 c | no | 0.775 (0.77–0.78) | 0.771 (0.76–0.78) | 0.803 (0.79–0.81) | 0.623 (0.60–0.64) |
| JEPA D2 c | no | 0.778 (0.77–0.79) | 0.796 (0.79–0.81) | 0.804 (0.79–0.81) | 0.630 (0.61–0.65) |
| JEPA D3 c | no | 0.774 (0.77–0.78) | 0.800 (0.79–0.81) | 0.797 (0.79–0.81) | 0.633 (0.61–0.65) |
| JEPA D1 c | yes | **0.779 (0.77–0.79)** | 0.769 (0.76–0.78) | 0.805 (0.79–0.81) | 0.617 (0.60–0.63) |
| JEPA D2 c | yes | 0.779 (0.77–0.79) | 0.795 (0.79–0.80) | 0.805 (0.79–0.81) | 0.632 (0.61–0.65) |
| JEPA D3 c | yes | 0.775 (0.77–0.78) | 0.802 (0.79–0.81) | 0.799 (0.79–0.81) | 0.640 (0.62–0.66) |
| JEPA D1 ŷ | yes | 0.773 (0.77–0.78) | 0.767 (0.75–0.78) | 0.799 (0.79–0.81) | 0.618 (0.60–0.64) |
| JEPA D2 ŷ | yes | 0.776 (0.77–0.78) | 0.799 (0.79–0.81) | 0.800 (0.79–0.81) | 0.637 (0.62–0.66) |
| JEPA D3 ŷ | yes | 0.769 (0.76–0.78) | 0.795 (0.79–0.80) | 0.793 (0.78–0.80) | 0.630 (0.61–0.65) |
| JEPA D2 concat hist c | yes | 0.774 (0.77–0.78) | 0.792 (0.78–0.80) | 0.804 (0.79–0.81) | 0.644 (0.63–0.66) |
| JEPA D2 concat hist ŷ | yes | 0.774 (0.77–0.78) | 0.791 (0.78–0.80) | 0.795 (0.78–0.80) | 0.630 (0.61–0.65) |
| JEPA D2 Z transformer c | yes | 0.779 (0.77–0.79) | **0.821 (0.81–0.83)** | 0.805 (0.80–0.81) | 0.638 (0.62–0.66) |
| JEPA D2 Z transformer ŷ | yes | 0.774 (0.77–0.78) | 0.812 (0.80–0.82) | 0.796 (0.79–0.80) | 0.620 (0.60–0.64) |
| bag of codes | yes | 0.755 (0.75–0.76) | 0.742 (0.73–0.75) | 0.784 (0.78–0.79) | 0.603 (0.59–0.62) |
| demographics | – | 0.648 (0.64–0.66) | 0.708 (0.70–0.72) | 0.627 (0.62–0.64) | 0.588 (0.57–0.61) |
| random | – | 0.492 (0.48–0.50) | 0.500 (0.49–0.51) | 0.498 (0.49–0.51) | 0.477 (0.46–0.50) |

**PPV top 5 %**, best in bold:

| Map | History | AKI | CKD | Sepsis | T2D |
| --- | --- | --- | --- | --- | --- |
| prevalence π | | 0.152 | 0.072 | 0.098 | 0.041 |
| BERT D1 | – | 0.55 | 0.27 | 0.48 | 0.08 |
| BERT D2 | – | 0.51 | 0.31 | 0.48 | 0.09 |
| BERT D3 | – | 0.49 | 0.31 | 0.46 | 0.08 |
| JEPA D1 c | no | 0.55 | 0.27 | **0.50** | 0.09 |
| JEPA D2 c | no | 0.54 | 0.29 | 0.48 | 0.10 |
| JEPA D3 c | no | 0.50 | 0.30 | 0.45 | 0.10 |
| JEPA D1 c | yes | **0.56** | 0.27 | 0.49 | 0.09 |
| JEPA D2 c | yes | 0.54 | 0.31 | 0.48 | **0.11** |
| JEPA D3 c | yes | 0.50 | 0.31 | 0.45 | 0.10 |
| JEPA D1 ŷ | yes | 0.54 | 0.25 | 0.47 | 0.07 |
| JEPA D2 ŷ | yes | 0.53 | 0.28 | 0.47 | 0.08 |
| JEPA D3 ŷ | yes | 0.49 | 0.30 | 0.45 | 0.10 |
| JEPA D2 concat hist c | yes | 0.55 | 0.32 | 0.50 | 0.10 |
| JEPA D2 concat hist ŷ | yes | 0.53 | 0.29 | 0.47 | 0.08 |
| JEPA D2 Z transformer c | yes | 0.52 | 0.32 | 0.48 | 0.08 |
| JEPA D2 Z transformer ŷ | yes | 0.51 | **0.32** | 0.47 | 0.09 |
| bag of codes | yes | 0.56 | 0.28 | 0.49 | 0.09 |
| demographics | – | 0.30 | 0.18 | 0.17 | 0.08 |
| random | – | 0.15 | 0.07 | 0.11 | 0.04 |

- Every learned map is far above demographics and random (≈ 0.5): the maps carry real risk.
- BERT and JEPA beat bag of codes on AUROC for all four diseases (+0.02 to +0.06), but only match it in the top 5 %.
- BERT ≈ JEPA without history ≈ JEPA with history: within 0.015 AUROC everywhere, with overlapping intervals. ŷ never beats c.
- D2 / D3 help the lab-defined diseases (CKD: D1 0.76–0.77, D2 / D3 0.79–0.80); D1 is as good for AKI and sepsis.
- No leakage: train − test AUROC from −0.012 to +0.019 over all maps.

**JEPA variants (D2; spec in `jepa\README.md`, section Variants).** H = 180 in brackets.

| Map c | AKI | CKD | Sepsis | T2D | Coverage |
| --- | --- | --- | --- | --- | --- |
| JEPA D2 | 0.779 (0.786) | 0.795 (0.804) | 0.805 (0.810) | 0.632 (0.625) | 0.87–0.92 |
| concat hist (A) | 0.774 (**0.787**) | 0.792 (0.813) | 0.804 (**0.815**) | 0.644 (**0.645**) | 0.84–0.89 |
| Z transformer (B) | 0.779 (0.781) | **0.821** (**0.826**) | 0.805 (0.812) | 0.638 (0.621) | 0.88–0.92 |

- Z transformer, CKD: 0.795 → 0.821, intervals apart (0.786–0.805 vs 0.813–0.829); test 0.829, train 0.819. Best map of all for CKD at both horizons; PPV top 5 % CKD 0.32 (ŷ 0.323, best of all). Other diseases equal to JEPA D2; T2D PPV lower (0.085 vs 0.105).
- concat hist: within ±0.012 of JEPA D2 at H = 365 (T2D +0.012, ties BERT D2); best of all maps at H = 180 for AKI, sepsis and T2D; best sepsis PPV (0.50); coverage 2–4 points lower (cause not checked).
- ŷ stays at or below c in AUROC for both variants; in PPV it is higher only for the Z transformer, CKD and T2D.
- A better JEPA objective (pred_ratio 0.672 → 0.659 → 0.638) does not carry over evenly: reading every token helps CKD (repeated creatinine and eGFR in the context), even day pooling helps the short horizon, nothing fixes T2D.

**JEPA variants (D3, 2026-11-27).** AUROC (95 % interval), PPV top 5 % in brackets; validation, H = 365.

| Map | AKI | CKD | Sepsis | T2D |
| --- | --- | --- | --- | --- |
| JEPA D3 c | 0.775 (0.50) | 0.802 (0.31) | 0.799 (0.45) | 0.640 (0.10) |
| Z transformer D3 c | 0.774 (0.48) | 0.833 (0.34) | 0.798 (0.45) | 0.638 (0.09) |
| Z transformer D3 ŷ | 0.768 (0.48) | 0.817 (0.34) | 0.793 (0.44) | 0.633 (0.08) |
| hist_z D3 c (recent window only) | **0.776** (0.50) | **0.834** (**0.36**) | **0.804** (0.46) | 0.645 (0.09) |
| hist_z D3 ŷ | 0.770 (0.51) | 0.818 (0.34) | 0.797 (0.45) | 0.639 (0.10) |
| hist_z D3 query | 0.768 (0.51) | 0.818 (0.34) | 0.793 (0.46) | **0.648** (0.10) |

- hist_z ties the Z transformer in AUROC (all within the intervals; test CKD 0.840 both). Slightly higher top 5 %: CKD PPV 0.358 vs 0.339 (test 0.378 vs 0.364), but inside each other's intervals (about ±0.03); AKI candidates tested negative 58 % vs 51 %.
- hist_z c holds no history token, yet CKD +0.032 over JEPA D3 c: the gain comes from training the encoder through a Z that reads tokens one by one, not from the history.
- ŷ ≈ query, both about 0.016 below c for CKD; query T2D 0.648 on val is 0.605 on test (noise).
- H = 180, CKD: Z transformer D3 0.838, hist_z D3 0.837.
- Neighbours: hist_z c shares 37 of 100 with Z transformer D3 c and 28 with JEPA D3 c (candidate Jaccard 0.35–0.46): same AUROC, different patients.

**JEPA variants (D2, hist_z added 2026-11-27).** AUROC, PPV top 5 % in brackets; validation, H = 365.

| Map | AKI | CKD | Sepsis | T2D |
| --- | --- | --- | --- | --- |
| JEPA D2 c | 0.779 (0.54) | 0.795 (0.31) | 0.805 (0.48) | 0.632 (0.11) |
| Z transformer D2 c | 0.779 (0.52) | **0.821** (0.32) | 0.805 (0.48) | 0.638 (0.08) |
| hist_z D2 c (recent window only) | 0.777 (0.53) | 0.817 (**0.34**) | **0.806** (0.48) | 0.625 (0.08) |
| hist_z D2 ŷ | 0.775 (0.52) | 0.806 (0.30) | 0.800 (0.48) | **0.650** (0.09) |
| hist_z D2 query | 0.775 (0.53) | 0.806 (0.32) | 0.796 (0.48) | 0.638 (0.09) |

- hist_z D2 ties Z transformer D2 in AUROC (CKD 0.809–0.826 vs 0.813–0.829; test 0.824 vs 0.830). CKD +0.022 over JEPA D2 c (intervals apart): the token-reading Z lifts CKD in all four runs (Z transformer and hist_z, D2 and D3).
- Top 5 % not stable: CKD PPV 0.337 vs 0.318 on val, 0.356 vs 0.376 on test; the order flips, so the D3 top-5 % advantage is not confirmed. AKI candidates tested negative 60 % vs 57 % (same direction as D3); CKD 35 % vs 38 %.
- ŷ T2D 0.650 on val is 0.633 on test (noise, as for the D3 query). D3 vs D2 within hist_z: CKD 0.834 vs 0.817 (the raw value adds about 0.015, as in the Z transformer).
- H = 180: hist_z D2 c 0.782 / 0.827 / 0.812 / 0.604 (AKI / CKD / sepsis / T2D); CKD between Z transformer D2 (0.826) and hist_z D3 (0.837). Coverage at H = 365: 0.88–0.93.
- Neighbours: hist_z D2 c shares 38 of 100 with Z transformer D2 c (31 for the query map) and 30 with JEPA D2 c; candidate Jaccard 0.35–0.51. Same picture as D3.
- Conclusion: AUROC and PPV do not separate the two variants on D2 or D3; the choice needs embedding-quality checks (stability, clinical similarity of neighbours, candidate checks).

## R5 Map comparison

**Although BERT and JEPA barely differ in AUROC, their latent spaces differ a lot: they share only 3–6 of each point's 100 neighbours, and about 30 % of their candidate patients.**

**Neighbour overlap** (val points):

```math
\text{overlap}(A, B) = \frac{\sum_i w_i\, \frac{|N_A(i) \cap N_B(i)|}{K}}{\sum_i w_i}
```

- N_A(i), N_B(i): the K = 100 neighbours of point i in maps A and B
- w_i: patient weight; 0 = unrelated maps (random), 1 = the same neighbourhoods

**Candidate overlap** (per disease, top 5 %, H = 365):

```math
J(A, B) = \frac{|C_A \cap C_B|}{|C_A \cup C_B|}
```

- C_A, C_B: sets of candidate patients of the two lists

| Pair | Neighbour overlap | J AKI | J CKD | J sepsis | J T2D |
| --- | --- | --- | --- | --- | --- |
| BERT D1 vs JEPA D1 (no history) | 0.064 | 0.32 | 0.29 | 0.37 | 0.23 |
| BERT D2 vs JEPA D2 (no history) | 0.040 | 0.28 | 0.30 | 0.34 | 0.24 |
| BERT D3 vs JEPA D3 (no history) | 0.027 | 0.30 | 0.26 | 0.33 | 0.23 |
| JEPA D1, no history vs with | 0.749 | 0.64 | 0.59 | 0.66 | 0.48 |
| JEPA D2, no history vs with | 0.778 | 0.61 | 0.63 | 0.63 | 0.52 |
| JEPA D3, no history vs with | 0.807 | 0.66 | 0.64 | 0.67 | 0.53 |
| BERT D1 vs BERT D2 | 0.202 | 0.34 | 0.35 | 0.40 | 0.28 |
| BERT D2 vs BERT D3 | 0.431 | 0.44 | 0.44 | 0.53 | 0.34 |
| BERT D2 vs bag of codes | 0.104 | 0.31 | 0.33 | 0.39 | 0.24 |
| JEPA D2 vs bag of codes | 0.032 | 0.27 | 0.27 | 0.35 | 0.22 |
| BERT D2 vs random | 0.000 | 0.07 | 0.09 | 0.09 | 0.14 |
| JEPA D2 vs concat hist (c) | 0.389 | 0.44 | 0.44 | 0.53 | 0.34 |
| JEPA D2 vs Z transformer (c) | 0.346 | 0.40 | 0.42 | 0.48 | 0.34 |
| JEPA D2 vs concat hist (ŷ) | 0.456 | 0.49 | 0.47 | 0.54 | 0.39 |
| JEPA D2 vs Z transformer (ŷ) | 0.424 | 0.47 | 0.45 | 0.51 | 0.37 |
| concat hist vs Z transformer (c) | 0.272 | 0.36 | 0.38 | 0.44 | 0.29 |
| BERT D2 vs concat hist (c) | 0.038 | 0.26 | 0.29 | 0.34 | 0.24 |
| BERT D2 vs Z transformer (c) | 0.030 | 0.28 | 0.28 | 0.32 | 0.23 |

- JEPA training moved the neighbourhoods further from BERT than bag of codes is from BERT.
- The two variants keep only 35–39 of JEPA D2's 100 neighbours and 27 of each other's (encoder and Z learn together, so a new Z also gives a new encoder); both stay as far from BERT as JEPA D2 (3–4).
- The history block changes about a fifth of the neighbours and about 40 % of the candidates.
- Equal AUROC, different patients: the choice between maps rests on the lists (tested negatives, "not yet", expert review), not on AUROC.

**Centring** (`--center`, 2026-12-03): before the search, every point of a cosine map minus μ, the mean of the reference points (train, or the reference half with `--reference-fold`).

```math
\tilde x_i = x_i - \mu, \qquad \mu = \frac{1}{|\text{ref}|}\sum_{j \in \text{ref}} x_j
```

- Why: a patient vector is a mean of token vectors, and the tokens share a common direction. Averaging keeps the shared part and cancels the patient-specific parts, so long records crowd near μ and every cosine is high. Centring removes μ; the cosine then compares what differs between patients.
- Output in `<map>_ctr` (after `_ref<fold>`: `c_ref1_ctr`); the uncentred folders stay. The euclidean demo map is not changed (a shift changes no euclidean distance) and is written to `demo_ctr` for complete tables.
- Compare: `compare_maps.py --pairs JEPA_D3_hist_z/c:JEPA_D3_hist_z/c_ctr`.

## R6 Risk order around the anchors (check 2a, `order_check.py`, 2026-12-03)

Question: walking away from an anchor (a patient who gets X), do we meet first P (X in the horizon), then T (tested for X, all normal), then U (never tested)? A test means the clinician suspected X, so T > U in risk.

- **Maps**: always centred (cosine maps: minus the train mean, then unit length); no option.
- **Anchors**: points of the evaluated split (`--split`, default val) with status positive. All anchors are kept.
- **Pool**: all train points with status positive, tested negative or untested. Each patient weighs 1, shared among its pool points.
- **Per anchor**: the pool ranked by similarity; rank share 0 = closest, 1 = farthest.

```math
C(a) = \frac{1}{|S|}\sum_{(g,h) \in S} \mathbf{1}\big[m_g(a) < m_h(a)\big], \qquad S = \{(P,T), (P,U), (T,U)\}
```

- m_g(a): weighted median rank share of group g around anchor a
- a pair is left out when one of its groups has fewer than `min_group` = 30 pool patients (column `pairs`)
- C = 1: every pair in order; no order: C ≈ 0.5

```math
E_g(k) = \frac{W_g(k) / W(k)}{W_g / W}
```

- W_g(k): weight of group g in rank bin k (10 bins of equal size); W(k): weight of all groups in bin k; W_g, W: the same over the whole pool. E > 1: g over-represented in bin k. Expected near the anchor: E_P > E_T > 1 > E_U.

**Summary** (anchors weighted 1 / their patient's number of anchors): `mean_C` with a 95 % interval (resampling anchor patients) and `p_perm` (shuffles of the pool's group labels; with `n_perm` = 20 the smallest p is 1/21 = 0.048: raise it for the reported results); `share_all_in_order`, `share_none_in_order` (flat or reversed anchors, e.g. X without warning); `in_order_P_T`, `in_order_P_U`, `in_order_T_U`; `m_P`, `m_T`, `m_U`; `tested_share` = weight of T / (T + U) in the pool.

Example: an anchor with m_P = 0.09, m_T = 0.30, m_U = 0.80 → C = 1. A surprise anchor with m_P = 0.60, m_T = 0.59, m_U = 0.61 → C = 1/3 or 2/3 by chance. Bad anchors are not removed: they lower `share_all_in_order` but do not favour any map.

Read a map against `demo` and `bag`: tested patients have richer records, and rich records lie close to each other.

## R7 PPV order: is the top of r the densest interval? (`ppv_order.py`, 2026-12-30)

Question: a lift of 4.6 says the top 5 % of r holds more positives than average. Does another interval of r hold even more? Reads the saved scores of R4: no neighbour search, no GPU.

- **Intervals**: the evaluated points ranked by r, cut in K = 20 intervals of equal patient weight. Interval 20 = the top 5 % of PPV_5. Points without a score get π, as in R4.
- **Ties**: r is a share of about 100 neighbours, so many points have the same r. A tie that crosses a cut gives both sides the positive rate of the whole tie (the average over all random orders).

```math
\text{PPV}_k = \frac{\sum_{i \in I_k} w_i\, y_i}{\sum_{i \in I_k} w_i}, \qquad \rho = \text{corr}\big(\text{rank}(\bar r_k),\ \text{rank}(\text{PPV}_k)\big), \qquad \Delta_{\text{top}} = \text{PPV}_K - \max_{k < K} \text{PPV}_k
```

- I_k: interval k of r (1 = lowest); r̄_k: its mean r; w: patient weights; y: own label
- ρ (Spearman, average ranks for ties): 1 = PPV always rises with r, 0 = no monotonic link
- Δ_top > 0: the top interval is the densest

**Lower bound of Δ_top**: the smallest, over the 19 other intervals, of the 2.5 % bootstrap bound of PPV_20 − PPV_k (2,000 resamples of patients, cuts made again each time). All 19 differences must be above 0, so no correction for multiple tests is needed.

| Verdict | Condition |
| --- | --- |
| `top_is_densest` | lower bound of Δ_top > 0 |
| `other_is_denser` | some interval is above the top, with bounds valid for the 19 intervals together |
| `not_separated` | neither: the data cannot say |

Read Δ_top first: if only the two highest intervals are swapped, ρ is still 0.998. `not_separated` is not a failure of the map: intervals 19 and 20 are close in r, and a rare disease has few positives in each. Verdicts are per disease and horizon, not corrected over diseases.

## R8 PPV in the top n %, for any horizon (`ppv_curve.py`, 2026-12-30)

R7 asks if the map ranks the risk correctly. R8 gives the numbers to choose the list size n and the horizon H per disease, instead of 5 % and 365 days.

**What depends on H: only the labels.** `build_labels.py` now also saves `times.parquet` (per point and disease: T, onset, exclusion, death, last visit). One label per H follows from it, and r for this H uses only the labels of this H.

| | New H needs a new embedding? | New neighbour search? | New labels, r, PPV? |
| --- | --- | --- | --- |
| BERT, JEPA c, bag, demo, random | no | no | yes |
| ŷ, query (Z reads H as L) | yes | yes | yes |

ŷ and query maps are therefore evaluated at their own H only, and Z was trained on L ≤ 365 days.

**Two PPVs**, because a patient who is dead or lost before T + g + H is not a known negative:

```math
\text{PPV}^{\text{known}}_n = \frac{\sum_{i \in \text{top } n} w_i\,\mathbb{1}[\text{positive}]}{\sum_{i \in \text{top } n} w_i\,\mathbb{1}[\text{positive or known negative}]}, \qquad
\text{PPV}^{\text{all}}_n = \frac{\sum_{i \in \text{top } n} w_i\,\mathbb{1}[\text{positive}]}{\sum_{i \in \text{top } n} w_i}
```

- top n: the n % highest r; known: ranked among known outcomes (n = 5 is PPV_5 of R4); all: ranked among everybody at risk at T, as a hospital would do, since nobody knows at T who comes back
- Known is too high when H is long: a positive counts even if the patient leaves after the onset, a negative only if the patient is still seen at T + g + H. All is too low as a risk: X after leaving is never seen. If patients leave independently of their risk, the true PPV is between the two.
- Example: 1,000 people in the top 5 %, 120 get X, 280 seen X-free at the end, 600 lost: known = 120 / 400 = 0.30, all = 120 / 1,000 = 0.12.
- `known_share` (share of the people at risk with a known outcome) falls as H grows. Do not compare PPV^known between horizons without it.
- Recall = share of all positives that are in the top n %. PPV falls with n, recall rises: choose n on val, report test once.

Default grid: H every 30 days up to 3 years, plus the horizons of the plots. A horizon with fewer than 100 positive patients is left out.

## Tests (synthetic data, 300 patients)

- Points: the landmark token's day = T in D1, D2, D3; patient lengths match the master table.
- Vectors = a direct computation one context at a time (difference = float16 rounding); `context_at` leaves training samples unchanged. Same check for the concat hist and Z transformer runs (c and ŷ, max |diff| 1e-4 and 5e-4).
- Labels: 12 hand-made cases (one per status, boundaries included); every label = a plain-loop recomputation; KDIGO, CKD run, antibiotic runs and ASE on hand cases.
- Neighbours = brute-force search; r = a direct count; AUROC = scikit-learn; overlap = a brute-force count.
- Centring and order check (2026-12-03, 900 synthetic patients, `make_synth_order.py`): `score.py` without `--center` = the earlier `score.py` (neighbours, scores, metrics identical); `--center` = the earlier `score.py` on vectors centred by hand on the train mean; demo map identical with and without. `order_check.py`: medians, C and enrichment = a plain numpy recomputation; a group with few patients drops its pairs; y_hat maps use their own horizon only; the random map gives mean C ≈ 0.5.
- Reference fold (2026-11-29): without a fold, metrics, scores and neighbours are identical to the earlier `score.py`; with fold 1 every neighbour is a train point of an odd patient p (never the own patient), neighbours = brute force on that half, π = the patient-weighted rate of that half; Z2 maps = Z2 run on each context alone (float16 rounding).

- PPV order (2026-12-30, `test_ppv_order.py`): ties = the average of 3,000 random orders; ρ = scipy; the swapped case gives `other_is_denser`; run after `score.py`'s own functions, the top interval agrees with PPV_5. When the top and the next interval have the same true PPV (about 690 simulated data sets), `top_is_densest` came out in 2.9 % (target 2.5 %).

- PPV curves (2026-12-30, `test_ppv_curve.py`): the label derived from `times.parquet` = the label of `build_labels.py` for 5 horizons and 2 gaps; PPV and recall = a direct count; with patients leaving at random the true PPV lies between the two PPVs; n = 5 agrees with PPV_5 of `score.py`; ŷ maps keep their own horizon.
- Run time with random neighbours, 154,486 evaluated points, one CPU core: 0.6 s per disease and horizon (200 resamples), so about 4 minutes per map for 10 diseases × 39 horizons.

## Commands

From `C:\Users\yy\Desktop\codes_PhD\jepa_mimic\resilience`; the bag baseline needs `pip install scikit-learn scipy`.

```
python build_points.py
python build_labels.py
python embed_points.py --run D:\MIMIC\jepa_model\JEPA_D1                  # also JEPA_D2, JEPA_D3
python embed_points.py --run D:\MIMIC\jepa_model\JEPA_D1 --no-history     # saved as JEPA_D1_nohist
python embed_points.py --bert-run D:\MIMIC\bert_model\D1_min50_20261120_xxxx   # saved as BERT_D1
python embed_points.py --bert-run D:\MIMIC\bert_model\D2_min50
python embed_points.py --bert-run D:\MIMIC\bert_model\D3_min50
python embed_points.py --baseline bag                                     # also demo, random
python score.py --embedding JEPA_D1 JEPA_D2 JEPA_D3 JEPA_D1_nohist JEPA_D2_nohist JEPA_D3_nohist BERT_D1 BERT_D2 BERT_D3 bag demo random
python compare_maps.py
```

Variants A and B (after `train_jepa.py --variant concat_hist` / `--variant z_transformer`, see `jepa\README.md`):

```
python embed_points.py --run D:\MIMIC\jepa_model\JEPA_D2_concat_hist                # maps c (512), yhat_g0_h365, yhat_g0_h180
python embed_points.py --run D:\MIMIC\jepa_model\JEPA_D2_z_transformer              # maps c (256), yhat_g0_h365, yhat_g0_h180
python embed_points.py --run D:\MIMIC\jepa_model\JEPA_D2_concat_hist --no-history   # optional: JEPA_D2_concat_hist_nohist
python score.py --embedding JEPA_D2_concat_hist JEPA_D2_z_transformer
python compare_maps.py                     # default pairs now include the variants (pairs not built yet are skipped)
```

Variant hist_z (after `train_jepa.py --variant hist_z`): also writes the maps `query_g0_h365` and `query_g0_h180` (Z's final query: recent window + history + age at T).

```
python embed_points.py --run D:\MIMIC\jepa_model\JEPA_D3_hist_z     # maps c, yhat_g0_h365/h180, query_g0_h365/h180
python embed_points.py --run D:\MIMIC\jepa_model\JEPA_D2_hist_z
python score.py --embedding JEPA_D3_hist_z JEPA_D2_hist_z
python compare_maps.py                     # adds JEPA_Dk vs JEPA_Dk_hist_z and JEPA_Dk_z_transformer vs JEPA_Dk_hist_z
```

Diagnosis predictor Z2 (after `jepa\train_dx_predictor.py --jepa-run D:\MIMIC\jepa_model\JEPA_D3_hist_z`, see `jepa\README.md`):

```
python embed_points.py --dx-run D:\MIMIC\jepa_model\JEPA_D3_hist_z_dx_f0     # maps dx_yhat_g0_h365/h180, dx_query_g0_h365/h180
python score.py --embedding JEPA_D3_hist_z_dx_f0                             # reference = train fold 1 (from info.json)
python score.py --embedding JEPA_D3_hist_z --map c --reference-fold 1        # c on the same reference -> c_ref1
python compare_maps.py --pairs JEPA_D3_hist_z/c_ref1:JEPA_D3_hist_z_dx_f0/dx_yhat_g0_h365 JEPA_D3_hist_z/c_ref1:JEPA_D3_hist_z_dx_f0/dx_query_g0_h365
python compare_maps.py                     # restores the default table (--pairs overwrites compare_maps.csv)
```

New BERT runs, one tokenization folder at a time (2026-12-04). `embed_points.py` builds the JEPA-format arrays of the folder the first time (D1 for the bag map, D2 / D3 for BERT), and stops when the arrays and the run do not share the token key (folder or vocabulary differ): set `MIMIC_OUT` to the run's key in every new window.

```
$env:MIMIC_OUT = "D:\MIMIC\out_code"                # then the same with out_label and the _label runs
python build_points.py
python build_labels.py
python embed_points.py --bert-run D:\MIMIC\bert_model\D2_min50_code     # saved as BERT_D2
python embed_points.py --bert-run D:\MIMIC\bert_model\D3_min50_code     # saved as BERT_D3
python embed_points.py --baseline bag
python embed_points.py --baseline demo
python embed_points.py --baseline random
python score.py --embedding BERT_D2 BERT_D3 bag demo random
python score.py --embedding BERT_D2 BERT_D3 bag demo random --center
python order_check.py --embedding BERT_D2 BERT_D3 bag demo random
```

Same points in both folders? (prints counts only)

```
python -c "import polars as pl; a=pl.read_parquet(r'D:\MIMIC\out_code\resilience\points.parquet'); b=pl.read_parquet(r'D:\MIMIC\out_label\resilience\points.parquet'); k=['subject_id','episode_id','T_day','split']; print(a.height, b.height, a.select(k).join(b.select(k), on=k).height)"
```

Three equal numbers: the same points with the same landmark day. Otherwise compare code and label maps on the points they share.

Centring and risk order (2026-12-03):

```
python score.py --embedding JEPA_D3_hist_z BERT_D3 bag demo random --center      # maps c_ctr, ... (old folders stay)
python compare_maps.py --pairs JEPA_D3_hist_z/c:JEPA_D3_hist_z/c_ctr
python order_check.py --embedding JEPA_D3_hist_z BERT_D3 bag demo random         # always centred; anchors from val
python order_check.py --collect                                                   # only rebuild order_all.csv
```

PPV order (2026-12-30), after `score.py`; plots need `pip install matplotlib`:

```
python ppv_order.py --embedding JEPA_D3_hist_z --map c_ctr
python ppv_order.py --embedding JEPA_D3_hist_z --map c_ctr --split test          # once, at the end
python test_ppv_order.py                                                         # synthetic tests, no MIMIC data
```

PPV curves (2026-12-30): run `build_labels.py` once more to write `times.parquet`, no new embedding:

```
python build_labels.py
python ppv_curve.py --embedding JEPA_D3_hist_z --map c_ctr
python test_ppv_curve.py                                                         # synthetic tests, no MIMIC data
```

Options:

```
python embed_points.py --run D:\MIMIC\jepa_model\JEPA_D3 --checkpoint last.pt    # saved as JEPA_D3_last
python embed_points.py --run D:\MIMIC\jepa_model\JEPA_D3 --batch 64              # if the GPU runs out of memory
python build_labels.py --diseases ckd aki                                        # some diseases only
python score.py --embedding JEPA_D3 --map c                                      # one map
python score.py --collect                                                        # rebuild metrics_all.csv only
python compare_maps.py --pairs BERT_D2/c:JEPA_D2/c --q 0.10
```
