# State-dependent speculative decoding

Code and inputs for *Who Gets to Speculate? State-Dependent Speculative Decoding in Batched Language-Model Serving*.

Use Bash, GCC (or Clang available as gcc), Python 3.9+ and the packages in requirements.txt. Run from the repository root.

```sh
python3 -m pip install -r requirements.txt
bash run_all.sh
```

The script builds the C simulator, verifies both input checksums and runs the analyses. Allow at least 4 GB of memory and about an hour or more depending on the machine. The two-class Markov decision problems take the most time. Floating-point diagnostics can differ slightly across platforms.

The scripts in src/ write numerical results to output/, LaTeX tables to tables/ and five figures to figures/. See run_all.sh for the order and src/tables.py and src/make_figures.py for the mapping to exhibits. The stability example reports grid estimates. The main replay uses ten evaluation replications and the acceptance and cost sweeps use five. The six time windows include all arrivals.

Original code uses the [MIT license](LICENSE). The two unchanged [Microsoft Azure 2023 traces](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md) are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [data attribution and checksums](data/NOTICE_CC_BY_4.0.txt).
