# State-Dependent Speculative Decoding in Batched Language-Model Serving

Replication code and input traces for *"Who Gets to Speculate? State-Dependent Speculative Decoding in Batched Language-Model Serving"*.

## Requirements

- C compiler (`gcc` or `clang`) and a POSIX shell.
- Python 3.9+ with packages listed in `requirements.txt` (`numpy`, `scipy`, `pandas`, `matplotlib`).
- Approximately 4 GB RAM. Running the full pipeline takes roughly one hour on two CPU cores (the capped two-class MDP solves and factorial grid account for most of the runtime).

Install Python dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

From the repository root, run:

```bash
bash run_all.sh
```

`run_all.sh` compiles `src/sim.c` into `src/libsim.so` with `-O2 -ffp-contract=off`, verifies the SHA-256 checksums of the input traces via `src/check_data.py`, executes all numerical experiments, and writes intermediate CSV/NPZ outputs (`output/`), LaTeX tables (`tables/`), and grayscale PNG figures (`figures/`).

## Repository Structure

| Path | Description |
|---|---|
| `run_all.sh` | End-to-end replication entry point |
| `requirements.txt` | Python package requirements |
| `LICENSE` | MIT License (original code only) |
| `data/` | Unchanged Microsoft Azure 2023 LLM inference traces (code and conversation) and `NOTICE_CC_BY_4.0.txt` |
| `src/check_data.py` | SHA-256 checksum verifier for `data/*.csv` |
| `src/config.py` | Roofline step-time calibration, effective acceptance (Lemma 1), trace loader |
| `src/model.py` | Closed-form single-class and multi-class index calculations |
| `src/sim.c`, `src/simwrap.py` | C step-level continuous-batching decode simulator and `ctypes` wrapper |
| `src/mdp2.py` | Capped two-class average-cost MDP solver with policy iteration and Bellman bounds |
| `src/exp_single.py`, `src/exp_trace.py` | Helpers for single-class and trace-driven experiments |
| `src/theory_checks.py` | Random-instance numerical verification of analytical identities and structural rules (Section EC.2) |
| `src/run_single.py` | Single-class regime maps, load curves, and parameter sensitivity (Figures 1–2, Table 1, Table EC.1) |
| `src/run_validation.py` | Continuous-time models versus step-level simulation (Table 2, Tables EC.2–EC.3) |
| `src/run_twoclass.py` | Capped two-class MDP on the Azure mix with certificates and diagnostics (Table 3, Table EC.4, Figure 3c) |
| `src/run_factorial.py`, `src/diag_factorial_depths.py` | Nine two-class factorial designs and stationary depth comparison (Table 4, Section 6.5) |
| `src/run_stability.py` | Dense-grid evaluation of fluid-band quantities and Gillespie / step-level simulations (Table 5, Figure 4, Table EC.9) |
| `src/run_trace.py`, `src/run_trace_poisson.py` | Trace-driven simulations, six-window breakdown, shuffled Poisson control, and sweeps (Table 6, Figure 5, Tables EC.5–EC.8) |
| `src/tables.py` | Generates LaTeX tables (`tables/*.tex`) from `output/` |
| `src/figures.py`, `src/make_figures.py` | Generates 400 DPI grayscale figures (`figures/*.png`) from `output/` |

## Data Source and Licensing

- **Code (`src/`, `run_all.sh`)**: Released under the MIT License (`LICENSE`).
- **Input data (`data/`)**: The two trace files (`AzureLLMInferenceTrace_code.csv` and `AzureLLMInferenceTrace_conv.csv`) originate from the [Microsoft Azure Public Dataset (Azure LLM Inference Traces 2023)](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md) and are distributed unchanged under the [CC BY 4.0 license](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE). See `data/NOTICE_CC_BY_4.0.txt` for attribution and SHA-256 checksums.

## Reproducibility Notes

All stochastic simulations use fixed seeds. In the trace experiments, static depth benchmarks are selected on seeds 1–3; main, six-window, prompt-class, evenly spaced, and shuffled Poisson evaluations use seeds 11–20, and acceptance-mix, acceptance-sweep, and cost-sensitivity runs use seeds 11–15. Compilation disables fused multiply-add contraction (`-ffp-contract=off`) to reduce cross-platform floating-point variation.
