#!/usr/bin/env bash
# Reproduce every table and figure of "Who Gets to Speculate?" from the Azure 2023 traces.
# Requirements: gcc, Python >= 3.9 with numpy, scipy, pandas, matplotlib.
# Runtime: about one hour on two processor cores, most of it for the two-class Markov decision processes.
set -euo pipefail
cd "$(dirname "$0")/src"
mkdir -p ../output ../tables ../figures
gcc -O2 -ffp-contract=off -shared -fPIC -o libsim.so sim.c -lm
python3 check_data.py
python3 theory_checks.py         | tee ../output/log_theory_checks.txt
python3 run_validation.py        | tee ../output/log_validation.txt
python3 run_single.py            | tee ../output/log_single.txt
python3 run_stability.py         | tee ../output/log_stability.txt
python3 run_trace.py             | tee ../output/log_trace.txt
python3 run_trace_poisson.py     | tee ../output/log_trace_poisson.txt
python3 run_twoclass.py          | tee ../output/log_twoclass.txt
python3 run_factorial.py         | tee ../output/log_factorial.txt
python3 diag_factorial_depths.py | tee ../output/log_factorial_depths.txt
python3 tables.py
python3 make_figures.py
echo "Done. Tables in tables/, figures in figures/, raw outputs in output/."
