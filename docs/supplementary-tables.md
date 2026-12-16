# Supplementary Tables & Baseline Parameters (`Scaling Laws for Autoresearch Agents`)

Companion numerical tables for every supplementary check referenced as "in our repository" across Appendices B through G of [`paper.pdf`](../paper.pdf). Currency figures use `USD` to avoid Markdown math-delimiter collisions.

---

## 1. Appendix B.3 (Table B3): Retrospective Held-Out Schedule Transfer Parameters

Reproduced directly from the Hugging Face `v1.0` Parquet manifests by [`scripts/reproduce_schedule_transfer.py`](../scripts/reproduce_schedule_transfer.py). Each fitted curve below is frozen strictly on the 16 stopped VLIW Claude Haiku 5.5 single sessions (`p1-vliw`, $W \in [250\text{k}, 630\text{k}]$ generated tokens; $t \in [4, 120]$ rounds; $n = 870$ post-setup rounds for the micro-drift ODE).

### Frozen Training Parameters

| Forecast rule | Functional form ($W$ in units of $10^5$ tokens; $t$ in rounds) | Frozen parameters | Train RMSE (cyc) |
|---|---|---|---:|
| **Micro-drift ODE** | $L^\star + g_{\text{ref}}\,[1 + (q-1)\,\nu\,g_{\text{ref}}^{q-1}(W - W_{\text{ref}})]^{-1/(q-1)}$ | $L^\star = 1{,}020.4$, $q = 1.52$ ($\alpha_W = 1.93$), $\nu = 1.508 \times 10^{-2}$ / 100k tok, $W_{\text{ref}} = 2.50$, $g_{\text{ref}} = 489.8$ | — (PPML on 870 rounds) |
| **Power-law ($W$, free $\alpha_W$)** | $L^\star + c\,W^{-\alpha_W}$ | $L^\star = 1{,}084.2$, $c = 2{,}187.9$, $\alpha_W = 1.73$ | 7.0 |
| **Power-law ($W$, locked $\alpha_W = 1$)** | $L^\star + c\,W^{-1}$ | $L^\star = 926.9$, $c = 1{,}463.4$, $\alpha_W = 1.00$ | 11.6 |
| **Exponential ($W$)** | $L^\star + c\,\exp(-W / \tau)$ | $L^\star = 1{,}157.4$, $c = 2{,}294.5$, $\tau = 1.37$ ($137\text{k}$ tok) | 5.6 |
| **Log-linear ($W$)** | $c_0 + c_1 \ln W$ | $c_0 = 1{,}823.6$, $c_1 = -372.8$ | 23.2 |
| **Round-clock power law** | $L^\star + c\,t^{-\alpha}$ | $L^\star = 1{,}147.1$, $c = 1{,}872.7$, $\alpha = 1.13$ | 3.2 |

### Full Unseen Schedule Transfer Results (RMSE in cycles; endpoint error in parens)

*Grid note:* All five $W$-clock columns evaluate on the generated-token grid $W \in [250\text{k}, \text{Max } W]$ (endpoint `Obs End` at `Max W`), whereas `Pow(t)` evaluates on each cohort's round grid $t \in [4, t_{\max}]$ against its own round-grid endpoint (which can differ from `Obs End` when lower-token trajectories exit the `Max W` grid earlier, e.g., round-60 mean `1,196.4` vs. `1,145.7` at `678k` on `verdict-audit`).

| Unseen Schedule | $n$ | Max $W$ | Obs End | Micro-ODE | Pow($W$) | $\alpha_W=1(W)$ | Exp($W$) | Log($W$) | Pow($t$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stall refresh (`plateau-stock`, 220 rds) | 4 | 5,945k | 1,023.3 | **32.0 (+1)** | 37.3 (+63) | 58.7 (-72) | 79.1 (+134) | 354.4 (-723) | 100.2 (+126) |
| Every-round refresh (`stateless-stock`) | 4 | 18,950k | 1,023.3 | 340.1 (-2) | 337.6 (+61) | 349.7 (-89) | 345.7 (+134) | 688.7 (-1155) | **124.6 (+126)** |
| Effort high (`effort-high-vliw`, 60 rds) | 8 | 321k | 1,365.2 | 70.7 (+38) | 69.4 (+11) | 62.4 (+18) | 69.5 (+14) | **50.2 (+24)** | 171.8 (-172) |
| Held-out session (`width-holdout`, 30 rds) | 16 | 589k | 1,208.8 | 30.0 (-2) | 37.4 (-22) | 38.2 (-33) | 37.5 (-20) | 43.1 (-46) | **12.5 (-1)** |
| Held-out session (`depth-width`, 30 rds) | 16 | 541k | 1,198.3 | 36.4 (+30) | 28.9 (+4) | 25.2 (-1) | 29.3 (+3) | 21.8 (-4) | **20.6 (-16)** |
| Held-out session (`agents-sweep`, 120 rds) | 4 | 722k | 1,190.7 | 83.1 (-30) | 106.5 (-35) | 105.0 (-61) | 106.2 (-21) | 105.6 (-104) | **61.7 (-18)** |
| Held-out session (`verdict-audit`, 60 rds) | 8 | 678k | 1,145.7 | 28.8 (+28) | 21.6 (+19) | 22.6 (-3) | **21.4 (+28)** | 29.3 (-36) | 25.2 (-31) |

---

## 2. Appendix C.2–C.3: Adaptive Replays & Single-Run Forecast Checks

### Multi-Cap 2-Fold Disjoint Replay Sensitivity Check (Complementing Table C2)

Matched generated-token budget across the same 48 archived VLIW sessions (lower cycles is better). Whereas **Table C2** in the paper evaluates a **full-pool** within-cohort fixed-start baseline at 300k tokens (yielding fixed-start means `2,037.5 / 1,263.8 / 1,150.9 / 1,251.0` and adaptive gains `+619.0 / +153.3 / +104.9 / +152.4` cycles), this multi-cap sensitivity check uses a **2-fold disjoint** protocol (drawing fixed-start round-1 candidates strictly from the opposite half of each cohort), yielding identical adaptive means and slightly larger fixed-start gains across 200k–500k caps:

| Cohort | Token cap | Runs | Fixed-start (2-fold, cyc) | Adaptive (cyc) | Adaptive gain (cyc) |
|---|---:|---:|---:|---:|---:|
| Stock Haiku 5.5 | 200k | 16 | 3,170.3 | 2,512.9 | +657.5 |
| Stock Haiku 5.5 | 300k | 16 | 2,293.8 | 1,418.5 | +875.3 |
| Stock Haiku 5.5 | 400k | 16 | 1,868.1 | 1,283.6 | +584.5 |
| Stock Haiku 5.5 | 500k | 16 | 1,724.7 | 1,215.8 | +508.9 |
| Stock Sonnet 5.5 | 200k | 16 | 1,312.0 | 1,186.9 | +125.1 |
| Stock Sonnet 5.5 | 300k | 16 | 1,265.5 | 1,110.6 | +154.9 |
| Stock Sonnet 5.5 | 400k | 16 | 1,244.8 | 1,072.3 | +172.5 |
| Stock Opus 5.5 | 200k | 8 | 1,248.6 | 1,110.8 | +137.9 |
| Stock Opus 5.5 | 300k | 8 | 1,244.4 | 1,046.0 | +198.4 |
| Variant Haiku 5.5 | 200k | 8 | 1,282.8 | 1,174.4 | +108.5 |
| Variant Haiku 5.5 | 300k | 8 | 1,265.6 | 1,098.6 | +167.0 |
| Variant Haiku 5.5 | 400k | 8 | 1,246.7 | 1,061.6 | +185.0 |

### Prospective Single-Run Forecasts (Round 5 $\to$ Round 20, VLIW Haiku 5.5, $n = 8$)

| Method | MAE using forecast work (cyc) | MAE using realized work $W$ (cyc) |
|---|---:|---:|
| Carry forward round-5 score | 97.25 | 97.25 |
| Anchored power law (frozen protocol) | 102.89 | **33.03** |
| Integrated drift (28 archival families) | 57.13 | **25.40** |

*Note:* 90% prediction-interval coverage is 8/8 on VLIW and 7/8 on Telemetry (one stalled Telemetry outlier finished +4,177 B/log above forecast; Telemetry median AE favors the power law at 130 vs. 210 B/log).

### Telemetry Decode-Rule Sensitivity (34 runs, 100 common logs)

Across all three candidate-selection definitions (`incumbent` including 57,344 B failure penalties, `last_valid` carrying forward the last passing codec, and `envelope` taking the best passing codec through round $t$), the fitted Haiku floor remains stably inside **6,524–6,578 B/log** (unconstrained 90% profile CI `[6,340, 6,578]` B/log spanning $L_{\text{ref}} \approx 6{,}397$ B/log).

---

## 3. Appendix D.3–D.5: Null Controls, Prospective Stalls, and Upgrade Allocation

### Seven Null Harness Controls (App. D.3)

Every intervention below raises none of the three factors in Eq. (3) and yields no statistically reliable lift over paired controls:

| Intervention | Task / Cohort | Key Outcome vs. Paired Control | Verdict |
|---|---|---|---|
| Periodic in-session verdict audits ($5\times$ thinking) | VLIW (`verdict-audit-vliw`, $n=8$, 60 rds) | 0/8 below 1,090; S30 mean 1,207.1 vs. 1,187.8; S60 mean 1,196.0 vs. 1,161.6 (best 1,103 vs. 1,101) | Null |
| Fuller persistent history records | VLIW (`every3-history`) | No improvement over concise `results.tsv` + `best/` | Null |
| Score-calibration prompt | AHC014 (`calib-branch`, `calib-ablation`, $n=6$) | $+1.7$ SE, non-significant vs. uncalibrated baseline | Null |
| Automatic branch merging | VLIW (`merge-pilot`, 12 phases) | 0/27 clean auto-merges on free members; $-0.31\%$ vs. fresh control (6/12) | Null |
| Region division of labor | VLIW (`division-pilot`, 6 phases) | Clean merges, but forfeits cross-cutting kernel gains | Null |
| Alternate team sync cadences | VLIW / AHC014 | Matches default per-round sharing within noise | Null |
| Centralized AHC014 coordinator | AHC014 | Does not outperform flat peer sharing | Null |

### Prospective Stall Interventions (App. D.4, Table D2 Follow-Up Details)

All 45 forked sessions ran up to 20 runner rounds under a USD 10 cap (review token spend included). Mean arm costs on VLIW: Continue USD 0.727, Restart USD 0.896, Review+Restart USD 2.224; on Telemetry: Continue USD 1.289, Restart USD 1.233, Review+Restart USD 1.558.

| Paired Comparison | VLIW ($n=8$, cycles saved; W/L/T) | Telemetry ($n=7$, B/log saved; W/L/T) |
|---|---:|---:|
| Restart vs. continue | +10.00 `[-1.75, +28.88]` (2/5/1) | +50.04 `[-1.78, +123.23]` (5/1/1) |
| Review + restart vs. continue | +15.38 `[-1.50, +36.00]` (6/1/1) | **+112.32 `[+12.71, +242.98]`** (5/0/2) |
| Review + restart vs. restart | +5.38 `[-3.88, +19.75]` (4/1/3) | +62.28 `[-81.83, +218.09]` (4/0/3) |

### GPT-6.3 Astra Single-Submission Upgrade Allocation (App. D.5, Retrospective)

Held-out savings averaged across the 15 stalled parents when allocating a fixed quota of stronger-model (`gpt-6.3-astra`) vs. baseline (`gpt-6.2-sol`) upgrade slots (4 Astra + 4 Sol on VLIW; 3 Astra + 4 Sol on Telemetry):

| Allocation Policy | VLIW (cycles saved) | Telemetry (B/log saved) | Telemetry excl. `t001` (B/log) |
|---|---:|---:|---:|
| Mean over all equal-count assignments | 48.50 | 893.38 | 339.80 |
| Least progress during 5-rd review probe | 55.75 | **962.88** | **360.92** |
| Largest current search loss | **57.50** | 939.84 | 334.04 |
| GPT-6.3 Astra selector ranking | **57.50** | 939.84 | 334.04 |
| GPT-6.2 Sol selector ranking | 44.50 | 833.86 | 290.32 |
| GPT-6.1 Terra selector ranking | 44.50 | 939.84 | 334.04 |

*Low-cap spend sensitivity (Telemetry, $n=7$):* at strict USD 0.30 and half-budget caps (before paying the review overhead), Review+Restart vs. Continue averages +8.76 to +24.08 B/log ($p \ge 0.375$), showing that review pays off only once enough post-review rounds remain to amortize the reviewer turn.

---

## 4. Appendix E.4: Telemetry Fixed-Budget Portfolio Replay (240 Total Rounds)

Ten archived Telemetry stall-refresh runs (`telemetry-plateau5`, patience 5, fraction 0), scored on the 100 common sealed logs (lower is better):

| Portfolio ($N \times S$) | Total rounds | Search-selected (B/log) | Common-log oracle (B/log) | Mean archived spend (USD) |
|---|---:|---:|---:|---:|
| $1 \times 60$ (baseline) | 60 | 7,156.30 | 7,156.30 | 8.28 |
| **$1 \times 240$ (deep serial)** | **240** | **6,805.39** | **6,805.39** | **30.32** |
| $2 \times 120$ | 240 | 6,891.07 | 6,875.00 | 30.29 |
| $4 \times 60$ | 240 | 6,980.11 | 6,965.97 | 33.12 |
| $8 \times 30$ | 240 | 7,109.69 | 7,057.64 | 32.64 |

Splitting 240 rounds across 2, 4, or 8 starts forfeits **85.7, 174.7, and 304.3 B/log** relative to one deep 240-round run.

---

## 5. Appendix F: Cross-Family Transfer (Codex GPT-6.2 Sol)

### Frozen Claude Curves Transferred to Full-Shell Sol Round-40 Mean (`1,034.0` cyc, $n = 8$)

| Predictor | Blind r40 forecast (cyc) | Error vs. 1,034.0 (90% CI) | r23-anchored delta error (90% CI) |
|---|---:|---:|---:|
| Frozen Haiku 5.5 curve | 1,145.2 | +111.2 `[+71.2, +154.4]` | -34.7 `[-49.0, -20.7]` |
| Frozen Sonnet 5.5 curve | 1,032.9 | -1.1 `[-26.4, +23.2]` | -0.2 `[-8.7, +8.5]` |
| Frozen Opus 5.5 curve | 970.0 | -64.0 `[-88.1, -41.9]` | -0.3 `[-8.7, +8.3]` |
| Sol's own r2–23 fit | 1,028.3 | -5.7 | — |
| Carry r23 forward | 1,043.9 | +9.9 | — |

### Zero-Shot Microscopic Log-Likelihood Transfer (No-Simulator Harness, Round-Only Baseline = 0)

| Cohort | Frozen Sonnet $\Delta$LL | Frozen Opus $\Delta$LL | Sol 4-param CV $\Delta$LL |
|---|---:|---:|---:|
| Stratified stalled starts (80 rounds) | **+10.35** | **+9.58** | +4.67 |
| From-scratch starts (320 rounds, bimodal 1,000 vs. 1,060 cyc basins) | -1.94 | -3.08 | — |

---

## 6. Appendix G.2–G.3: External Public Benchmarks (`Wang et al.` & `FrontierAI4S`)

### Disjoint 16-Pilot Width Holdouts Across 18 Cells (Wang et al., 1,803 Solo Agents)

Reproduced directly from [`data/wang_solo_scores.csv`](../data/wang_solo_scores.csv) (CC BY 4.0) via [`scripts/reproduce_external_disjoint.py`](../scripts/reproduce_external_disjoint.py). Summary across all four split protocols (median cell-level normalized error %, 2,000 splits/cell):

| Split Design | Bounded hard-edge (%) | Gaussian moments (%) | Log-linear (%) | Pilot-best carry-forward (%) | Gaussian curve (%) |
|---|---:|---:|---:|---:|---:|
| Same-pool in-sample ($N \le 16 \to M$) | **7.30** | 30.37 | 36.28 | — (in-sample 0.00) | 21.79 |
| **Disjoint 16 pilots $\to$ remaining 80–90 agents** | 18.97 | 33.18 | 37.43 | **17.59** | 25.38 |
| Disjoint 16 pilots $\to$ fixed 48 agents | 17.46 | 36.00 | 29.85 | **16.21** | 22.61 |
| Separate launch batches (16 $\to$ 48) | 21.13 | 37.27 | 30.26 | **19.11** | 22.76 |

*Within-batch parallel gain formula (App. G.2, Table G5):* Under uniform order statistics near a hard edge with $\mathbb{E}[L_{\text{edge}} - \max_N] = c / (N + 1)$, the expected gain from $N = 8 \to 16$ is $d = c\left(\frac{1}{9} - \frac{1}{17}\right) = \frac{8c}{153}$, while the expected gain from $N = 16 \to 48$ is $c\left(\frac{1}{17} - \frac{1}{49}\right) = \frac{32c}{833}$, giving the exact zero-parameter ratio $\frac{32/833}{8/153} = \frac{36}{49}$ and predicted gain $36d/49$. Across the 18 cells, $36d/49$ halves carry-forward error and wins **17/18** cells.

### FrontierAI4S v0.1 48-Hour Audit Summary (App. G.3, Table G6)

Snapshot `2026-11-18T0026Z` from [`openssi.dev/frontier-ai4s`](https://openssi.dev/frontier-ai4s/) (20 H100 AI-for-Science tasks $\times$ 2 agents = 40 runs, 1,151 sealed submissions, USD 38,492 total API spend):

| Agent | 48h Obs Mean | 1–12h Power-Law Forecast (OOS RMSE) | 1–12h Log-Linear Forecast (OOS RMSE) | Q1 $\to$ Q4 Gain/USD 100 Drop | Median Top-1 / Top-2 Leap Share | Late Sealed Regressions |
|---|---:|---:|---:|---:|---:|---:|
| Claude Fable 5.2 | 0.4232 | **0.4400 (0.0090)** | 0.4832 (0.0356) | **20.8$\times$** | 58% / 77% | 7 / 20 |
| GPT-6 Astra | 0.3558 | 0.3910 (0.0317) | **0.3545 (0.0084)** | **20.3$\times$** | 56% / 76% | 9 / 20 |
