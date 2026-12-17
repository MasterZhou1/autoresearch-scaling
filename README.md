<div align="center">

# Scaling Laws for Autoresearch Agents

**Yufa Zhou**<sup>1,2</sup> &middot; **Zeyi Zhang**<sup>1,3,4</sup> &middot; **Hao Mark Chen**<sup>1,5</sup> &middot; **Yu Li**<sup>6</sup><br>
**Zhiyi Shi**<sup>7,8</sup> &middot; **Kwan Kin Chan**<sup>9</sup> &middot; **Yu Mao**<sup>9</sup> &middot; **Anru R. Zhang**<sup>2</sup>

<sup>1</sup>Nonlinearity &ensp; <sup>2</sup>Duke University &ensp; <sup>3</sup>UC Berkeley &ensp; <sup>4</sup>Lawrence Berkeley National Laboratory &ensp; <sup>5</sup>Imperial College London<br>
<sup>6</sup>George Washington University &ensp; <sup>7</sup>Harvard University &ensp; <sup>8</sup>UIUC &ensp; <sup>9</sup>Independent Researcher

<br>

[![Paper](https://img.shields.io/badge/Paper-PDF-1F4E79?style=flat-square)](paper.pdf)
[![Project Page](https://img.shields.io/badge/Project_Page-nonlinearity.net-2C5282?style=flat-square)](https://nonlinearity.net/autoresearch-scaling)
[![Dataset](https://img.shields.io/badge/Dataset-Hugging_Face-374151?style=flat-square)](https://huggingface.co/datasets/MasterZhou/autoresearch-scaling)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25282241-1E3A5F?style=flat-square)](https://doi.org/10.5281/zenodo.25282241)
[![License](https://img.shields.io/badge/License-MIT-4B5563?style=flat-square)](LICENSE)

<br>

<img src="assets/fig_teaser.png" alt="Scaling Laws for Autoresearch Agents: Depth power law in generated tokens, Width 1/N hard edge, and 4x out-of-sample forecasts" width="96%">

</div>

---

Why does extra compute sometimes drive steady scientific progress and sometimes barely move the metric? Viewing **research as optimization** in program space across 1,426 controlled core runs (1,473 total with `nanochat`) and 32 public benchmarks separates scaling *within* a fixed capability boundary from *shifting* that boundary itself, governed by three predictable scaling laws along **depth**, **reach**, and **width**.

| Artifact | What it is | Link |
|---|---|---|
| **Paper** | Full technical report (PDF) | [`paper.pdf`](paper.pdf) / [Project Page](https://nonlinearity.net/autoresearch-scaling) |
| **Audit Map & Tables** | Claim-to-evidence index, supplementary appendix tables, and verbatim harness/intervention prompts | [`docs/claim-evidence-map.md`](docs/claim-evidence-map.md) / [`docs/supplementary-tables.md`](docs/supplementary-tables.md) / [`docs/prompts.md`](docs/prompts.md) |
| **Code & Scripts** | Fixed harness, 4 controlled tasks, scaling-law estimators, claim audit & figure scripts | This repository |
| **Data** | 1,473 controlled runs, full scrubbed transcripts, best code (2.86 GB, rev `v1.0`) | [Hugging Face](https://huggingface.co/datasets/MasterZhou/autoresearch-scaling) |
| **Archive DOI** | Permanent CERN Zenodo archive (concept DOI, resolves to latest release) | [`10.5281/zenodo.25282241`](https://doi.org/10.5281/zenodo.25282241) |
| **Viewer** | 12 curated trajectories (including a 4-agent sharing team relay) with synchronized charts and Python diffs | [Trajectory Viewer](https://nonlinearity.net/autoresearch-scaling/trajectories/) |

## Quick Start

Install in editable mode and run the offline test suite (verifies local task judges, noise injection, harness modules, and scaling-law estimators without network access):

```bash
pip install -e ".[dev]"
pytest
```

Download the pinned `v1.0` Parquet manifests (~7 MB, all 1,473 study runs and 52,875 experiments) and reproduce the headline Depth, Reach, and Width fits, paired statistical audit, schedule transfer (Table B3), external 18-cell disjoint holdouts (Table G4/G5), and core scaling figures:

```bash
python scripts/download_dataset.py --out data/hf_dataset --subset manifest
python scripts/reproduce_laws.py --data data/hf_dataset
python scripts/audit_claims.py --data data/hf_dataset
python scripts/reproduce_schedule_transfer.py --data data/hf_dataset
python scripts/reproduce_external_disjoint.py
python scripts/figures/reproduce_figures.py --data data/hf_dataset --out outputs/figures
```

You can also run `python scripts/reproduce_laws.py --download` to fetch automatically, or `python scripts/reproduce_laws.py --demo` for an offline synthetic verification.

### Running live agents

Live runs require the **Claude Code** (`claude`) or **Codex** (`codex`) CLI installed on `PATH`, plus `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`. Start a local CPU judge worker and launch the controller:

```bash
python -m ars.worker --task vliw --state worker_state
python -m ars.controller SPEC.json --workers http://127.0.0.1:PORT
```

For budget planning, a 30-round Claude Haiku 5.5 VLIW session costs roughly **USD 6** at provider list rates (the full 1,473-run controlled corpus totaled USD 11.8k in list-price spend across priced models).

---

## Three Scaling Laws

- **Depth (effective-work power law).** Counting cumulative generated tokens $W$ (thinking plus visible output) removes 91% to 99% cached history re-reads and effort decay, collapsing single sessions and context refreshes onto $L(W) = L^\star_\pi + c_W W^{-\alpha_W}$ with $\alpha_W = 1 / (q - 1)$ (where $q = 1.98 \pm 0.07$ is the single-round mean-drift elasticity, predicting $\alpha_W = 1.03$). Fitted strictly to stopped sessions, the curve forecasts unseen refreshes $8\times$ ahead on Haiku and $5.5\times$ ahead on Sonnet within ~1% of kernel runtime (and $4\times$ ahead in rounds).
- **Reach (breakthrough factorization into limiting floors).** Factoring $\mathbb{P}(\mathrm{breakthrough}) = \mathbb{P}(\mathrm{attempt})\,\mathbb{P}(\mathrm{propose}\mid\mathrm{attempt})\,\mathbb{P}(\mathrm{execute}\mid\mathrm{propose})$ via paired branches from identical stalled commits separates a **session floor** (cleared by clean context refreshes), an **idea floor** (cleared by out-of-session review, even from the same model), and an **execution floor** (cleared by richer tools or a stronger model).
- **Width (hard-edge scaling in parallel agents).** Independent best-of-$N$ runs stall against a fixed-depth hard edge $L(N) \approx L_{\mathrm{edge}} + c_N N^{-\alpha_N}$, closing the gap as $1/N$ whenever runs reach that edge with positive density. Refreshes, out-of-session review, and small solution-sharing teams cross that edge at test time.

<p align="center">
  <img src="assets/fig_frame.png" alt="Research as optimization in program space along depth, reach, and width" width="94%">
</p>

---

## Repository Structure

```text
autoresearch-scaling/
├── paper.pdf   # Full technical report (direct PDF)
├── docs/       # Claim-to-evidence map, supplementary appendix tables (supplementary-tables.md), and verbatim prompts (prompts.md)
├── data/       # Pinned external solo scores (wang_solo_scores.csv, CC BY 4.0) and Telemetry 100-log common-suite rescore (telemetry_common100.csv)
├── ars/        # Minimal fixed autoresearch harness (controller, runners, workspace, journal, mechanisms, noise, audit)
├── tasks/      # Controlled benchmarks and exact verifiers: vliw (+ variants), ahc014, telemetry, nanochat
├── vendor/     # Pinned upstream Anthropic VLIW take-home and Karpathy's autoresearch baselines
├── analysis/   # Standalone Depth, Reach, and Width scaling-law estimators and run-journal summarizer
├── scripts/    # Dataset downloader (HF v1.0), scaling-law reproduction, Table B3 transfer, external §7 holdouts, claim audit, and figure scripts
├── tests/      # Self-contained offline pytest suite for task judges, noise injection, harness modules, and fits
└── assets/     # Paper teaser and framework figures
```

### Paper-to-Repository Index

Every pointer to "our released repository" across the technical report maps directly to an artifact below:

| Paper Section | Referenced Material | Location |
|---|---|---|
| **§3, App. A** | Task generators, exact verifiers, sealed suites, and run census | `tasks/`, `ars/`, `scripts/audit_claims.py`, [HF `v1.0`](https://huggingface.co/datasets/MasterZhou/autoresearch-scaling) |
| **App. B.3 (Table B3)** | Frozen schedule-transfer baseline parameters and micro-ODE script | [`scripts/reproduce_schedule_transfer.py`](scripts/reproduce_schedule_transfer.py), [`docs/supplementary-tables.md`](docs/supplementary-tables.md) |
| **App. C.2–C.3** | Telemetry decode-rule checks, multi-cap adaptive replays, single-run `r5 -> r20` replays | [`docs/supplementary-tables.md`](docs/supplementary-tables.md), [`docs/claim-evidence-map.md`](docs/claim-evidence-map.md) |
| **App. D.1–D.5** | Verbatim prompts, 7 null-control arms, prospective stall costs, Astra upgrade allocation | [`docs/prompts.md`](docs/prompts.md), [`docs/supplementary-tables.md`](docs/supplementary-tables.md) |
| **App. E.1–E.4** | Combined 32-session VLIW edge, Telemetry 100-log edge, 240-round budget-split replay | [`scripts/audit_claims.py`](scripts/audit_claims.py), [`data/telemetry_common100.csv`](data/telemetry_common100.csv), [`docs/supplementary-tables.md`](docs/supplementary-tables.md) |
| **App. F** | Cross-family Codex GPT-6.2 Sol level transfer and zero-shot log-likelihood tables | [`docs/supplementary-tables.md`](docs/supplementary-tables.md) |
| **App. G.1–G.3** | Wang et al. 18-cell disjoint 16-pilot splits (1,803 agents), `36d/49` gain formula, FrontierAI4S summary | [`data/wang_solo_scores.csv`](data/wang_solo_scores.csv), [`scripts/reproduce_external_disjoint.py`](scripts/reproduce_external_disjoint.py), [`docs/supplementary-tables.md`](docs/supplementary-tables.md) |

---

## Acknowledgments

The single-GPU `nanochat` training task builds directly on Andrej Karpathy's [`autoresearch`](https://github.com/karpathy/autoresearch) repository (MIT, pinned under `vendor/autoresearch/`), and the VLIW kernel task builds on Anthropic's [`original_performance_takehome`](https://github.com/anthropics/original_performance_takehome) (pinned under `vendor/vliw-takehome/`).

## Citation

```bibtex
@techreport{zhou2026autoresearchscaling,
  author      = {Zhou, Yufa and Zhang, Zeyi and Chen, Hao Mark and Li, Yu and
                 Shi, Zhiyi and Chan, Kwan Kin and Mao, Yu and Zhang, Anru R.},
  title       = {Scaling Laws for Autoresearch Agents},
  institution = {Nonlinearity},
  type        = {Technical Report},
  year        = {2026},
  month       = dec,
  url         = {https://nonlinearity.net/autoresearch-scaling/},
  note        = {Code and artifact archive: https://doi.org/10.5281/zenodo.25282241}
}
```
