# mxopt

Reproducible Python framework for deterministic and stochastic territorial optimization, exact Lorenz-Gini spatial equity modeling, multi-solver cross-verification (`SciPy`, `Pyomo`/`HiGHS`, `Google OR-Tools`), and universal access to all public cubes in Data México (Secretaría de Economía).

## Installation

```bash
uv add "mxopt @ git+https://github.com/julihocc/mxopt.git@v0.1.0"
```

For local development:

```bash
uv sync --all-extras
uv run pytest -v
```

## Core Modules

- `mxopt.datamexico`: Universal client for Data México Tesseract API (`/cubes`, `/cubes/{cube}`, `/members`, `/data.jsonrecords`), reproducible snapshot cascade (`live -> local CSV/Parquet -> Hugging Face Hub / HTTPS`), `SHA-256` manifests, and parameter adapters for optimization solvers.
- `mxopt.network`: Geodesic Haversine distances, OSRM road-time matrix queries with deterministic fallback, and directed coverage graph construction in `NetworkX`.
- `mxopt.equity`: Exact post-hoc Gini and Ogryczak–Śliwiński Lorenz $k$-sum linearizations (`add_lorenz_k_sums`, `lorenz_gini_welfare_expr`, `add_gini_bound_constraints`).
- `mxopt.solvers`: Resilient `APPSI HiGHS` wrapper, cross-solver agreement verification, and LP dual shadow-price extraction.
- `mxopt.scenarios`: Ledoit–Wolf covariance shrinkage, lognormal shock scenario generation, and capacity-quantile clustering for Partial Benders Decomposition.
- `mxopt.reporting`: Automated LaTeX `booktabs` table export and publication plotting styles.
- `mxopt.audit`: Portable path checks, BibTeX integrity, Jupyter execution verification, and double-anonymization checks.

## Command-Line Interface

```bash
mxopt cubes --search remesas
mxopt describe banxico_mun_income_remittances
mxopt members banxico_mun_income_remittances --level State --locale es
mxopt fetch banxico_mun_income_remittances --drilldowns Municipality,Quarter --measures "Remittance Amount" --cut State=9 --out data/remesas_cdmx.csv
mxopt audit .
```
