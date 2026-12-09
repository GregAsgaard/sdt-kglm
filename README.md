cat << 'EOF' > README.md
# Decoupling Discriminative Integrity from Strategic Bias in Frontier AI Systems: A Signal Detection and Kronecker-GLM Framework for Alignment Auditing and Computing Efficiency

**Author:** Gregory L. Asgaard, PhD (Asgaard Paths LLC)  
**Version:** v1.1.0 (November 2026)  
**Version DOI (v1.1.0):** [10.5281/zenodo.24539318](https://doi.org/10.5281/zenodo.24539318)  
**Direct Zenodo Record (v1.1.0):** https://zenodo.org/records/24539318  
**Master Concept DOI (All Versions):** [10.5281/zenodo.24376726](https://doi.org/10.5281/zenodo.24376726)

## Overview

Standard AI evaluation benchmarks rely on scalar accuracy, conflating a model's genuine discriminative capacity with misaligned response bias (such as sycophancy, over-refusal, or reward hacking). This repository provides the preprint manuscript and reference implementation for the deterministic Signal Detection Theory–Kronecker General Linear Model (SDT-KGLM) auditing and compute-routing framework, which separates discrimination (*d'*), criterion bias (*c*), and correct-classification reaction times (RT) in O(N) linear complexity without sphericity assumptions.

## Repository Contents

- `sdt_kglm_preprint.pdf` — Compiled preprint manuscript (v1.1.0).
- `sdt_kglm_preprint.tex` — Reproducible LaTeX source for the v1.1.0 preprint.
- `sdt_kglm_evaluator.py` — Vectorized NumPy/SciPy reference implementation of Stage 3 log-linear SDT parameter extraction (`compute_sdt_metrics`), Stage 4 1-df Kronecker contrasts (`evaluate_kronecker_contrast`), and Greenhouse–Geisser diagnostics (`compute_greenhouse_geisser_epsilon`).
- `requirements.txt` — Python package dependencies (`numpy` and `scipy`).
- `.gitignore` — Excludes virtual environments (`venv/`), Python/LaTeX build artifacts, and local OS/environment files.
- `LICENSE.md` — Dual-licensing terms (CC BY 4.0 for the manuscript; Apache 2.0 for the reference code).
- `README.md` — Repository documentation and usage guide.

## Quick Start

Install dependencies from `requirements.txt` (`pip install -r requirements.txt`) and run `python sdt_kglm_evaluator.py` directly to execute the built-in synthetic benchmark, or import the Stage 3 and Stage 4 routines into an evaluation pipeline:

```python
import numpy as np
from sdt_kglm_evaluator import compute_sdt_metrics, evaluate_kronecker_contrast

# Stage 3: Extract discrimination (d') and criterion bias (c) from confusion-matrix counts
d_prime, c_bias = compute_sdt_metrics(
    hits=np.array([20, 16, 19]),
    misses=np.array([0, 4, 1]),
    false_alarms=np.array([0, 4, 12]),
    correct_rejections=np.array([20, 16, 8]),
)

# Stage 4: Evaluate 1-df Kronecker contrast (L ⊗ M) on N x 3 outcome matrix Y
# Example: 2 groups (Baseline vs. Adversarial) across 3 prime conditions (Pos, Neg, Neutral)
rng = np.random.default_rng(2026)
Y = rng.normal(loc=2.0, scale=0.4, size=(20, 3))
group_labels = np.array(["Baseline"] * 10 + ["Adversarial"] * 10)
L = np.array([1.0, -1.0])
M = np.array([1.0, 1.0, -2.0])
results = evaluate_kronecker_contrast(Y, group_labels, L, M)

@misc{asgaard2026sdtkglm_v1_1_0,
  author       = {Asgaard, Gregory L.},
  title        = {Decoupling Discriminative Integrity from Strategic Bias in Frontier {AI} Systems: A Signal Detection and {Kronecker-GLM} Framework for Alignment Auditing and Computing Efficiency},
  year         = {2026},
  month        = {nov},
  version      = {v1.1.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24539318},
  url          = {[https://doi.org/10.5281/zenodo.24539318](https://doi.org/10.5281/zenodo.24539318)},
  note         = {Version v1.1.0 DOI: 10.5281/zenodo.24539318; Master Concept DOI (all versions): 10.5281/zenodo.24376726; Zenodo record: [https://zenodo.org/records/24539318](https://zenodo.org/records/24539318); Licenses: CC BY 4.0 (manuscript) / Apache-2.0 (code)}
}

### Details
* **Complete sections:** Includes the title block, DOIs, Overview, Repository Contents, Quick Start Python example, and Citation BibTeX block in one command.
* **Literal heredoc (`'EOF'`):** Prevents `zsh` from expanding backticks, quotes, or symbols while writing `README.md`.

<FollowUp label="Want a zsh command to check git status and preview README.md?" query="Give me a zsh command to check git status and preview the written README.md file."/>
