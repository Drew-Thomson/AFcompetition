# AFcompetition

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![pytest](https://img.shields.io/badge/pytest-passing-success.svg)
![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)

[![Run Single Competition](https://img.shields.io/badge/Colab-Run_Single_Competition-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Drew-Thomson/AFcompetition/blob/main/AF_Competition_Screen.ipynb)
[![Run a Competition Tournament](https://img.shields.io/badge/Colab-Run_a_Competition_Tournament-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Drew-Thomson/AFcompetition/blob/main/AF_Competition_Tournament.ipynb)

AlphaFold Ensemble Competition Screen.

Automated pipeline for the methodology described in:
*AlphaFold Ensemble Competition Screens Enable Peptide Binder Design with Single-Residue Sensitivity* (DOI: 10.1021/acschembio.4c00418).

## Prerequisites

### Running in Google Colab (Recommended)
No local setup is required. 
1. Click one of the "Run in Colab" badges above depending on your desired workflow.
2. **Important:** Verify that Colab has assigned a GPU runtime **before** running any cells (`Runtime` -> `Change runtime type` -> select `T4 GPU` or better). Changing the runtime later will reset your environment and require you to re-run the setup.
3. Run the first setup cell in the notebook, which will automatically install ColabFold and its dependencies.

### Running Locally
* `colabfold_batch` must be installed and accessible via the system path.
* Python dependencies are listed in `requirements.txt`. Install via:
  ```bash
  pip install -r requirements.txt
  ```

## Usage

Execution is managed via two Jupyter Notebooks depending on your needs:

1. **`AF_Competition_Screen.ipynb`**: For a direct, single pairwise competition between two ligands.
2. **`AF_Competition_Tournament.ipynb`**: For screening a list of candidates in a "Winner Stays On" (King of the Hill) tournament to find the strongest binder.

**Note:** Both notebooks come pre-configured with a default example targeting MDM2 against p53 and PMI-derived peptide mutants. You can optionally mount your Google Drive within the notebooks for persistent storage of your generated structures and results.

User-configurable parameters include:
* `TARGET_SEQ`, `LIGAND_1_SEQ`, `LIGAND_2_SEQ` (or `BINDER_CANDIDATES` list): Amino acid sequences.
* `BINDING_SITE_RESIDUES`: Target chain residue indices defining the binding site (1-indexed).
* `NUM_SEEDS`: Number of structural models to generate.
* `RUN_NAME`: Subdirectory name for output isolation.
* `MIN_PLDDT`: Minimum mean pLDDT score for a model to be included in analysis.

## Pipeline Operations

1. **Generation**: Runs `colabfold_batch` with persistent XLA compilation caching (`.jax_cache`) and local `.a3m` MSA caching (`.msa_cache`, including a `SINGLE_SEQUENCE_LIGANDS` peptide mode that precomputes only the target MSA). Also provides `run_reference_screen` for screening candidates against a reference binder in a single `colabfold_batch` invocation, and process-group early termination in tournament mode.
2. **Analysis**: Filters generated models by `MIN_PLDDT` (and computes unbiased `ca_mean_plddt` alongside `ptm`/`iptm`). Optimizes an interface heavy-atom distance threshold (2.0 Å to 8.0 Å) via vectorized plateau-midpoint selection to maximize discrimination of singly bound states.
3. **Visualization**: Tallies binding states, lists output files for each state, displays colorblind-safe match charts, and renders the highest-confidence winning structure inline using `py3Dmol`.

## Development & Testing

Tests are implemented with `pytest`. Run tests via:
```bash
PYTHONPATH=. pytest tests/
```

Code styling is enforced with `ruff`. Run linting via:
```bash
ruff check .
```

## License

Distributed under the MIT License. See `LICENSE` for more information.