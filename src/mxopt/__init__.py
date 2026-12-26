"""mxopt: Universal Data Mexico client, territorial optimization, and spatial equity toolkit."""

from mxopt.audit import (
    audit_repository,
    check_bibtex_integrity,
    check_forbidden_terms,
    check_notebooks_executed,
    check_portable_paths,
    check_readme_transparency,
)
from mxopt.datamexico import (
    CubeSchema,
    DataMexicoClient,
    QueryResult,
    SnapshotSpec,
    audit_geo_completeness,
    load_or_fetch,
    sha256_file,
    to_indexed_parameter,
    to_matrix,
    write_dataset_manifest,
)
from mxopt.equity import (
    add_gini_bound_constraints,
    add_lorenz_k_sums,
    exact_gini,
    lorenz_gini_welfare_expr,
    lorenz_k_sum_expr,
)
from mxopt.network import (
    build_coverage_graph,
    fetch_osrm_matrix,
    haversine_km,
    pairwise_haversine_matrix,
)
from mxopt.reporting import apply_publication_style, export_booktabs_table
from mxopt.scenarios import (
    generate_lognormal_shock_scenarios,
    ledoit_wolf_shrinkage,
    partition_capacity_clusters,
)
from mxopt.solvers import (
    extract_lp_shadow_prices,
    solve_pyomo_highs,
    verify_solver_agreement,
)

__version__ = "0.1.0"

__all__ = [
    "CubeSchema",
    "DataMexicoClient",
    "QueryResult",
    "SnapshotSpec",
    "add_gini_bound_constraints",
    "add_lorenz_k_sums",
    "apply_publication_style",
    "audit_geo_completeness",
    "audit_repository",
    "build_coverage_graph",
    "check_bibtex_integrity",
    "check_forbidden_terms",
    "check_notebooks_executed",
    "check_portable_paths",
    "check_readme_transparency",
    "exact_gini",
    "export_booktabs_table",
    "extract_lp_shadow_prices",
    "fetch_osrm_matrix",
    "generate_lognormal_shock_scenarios",
    "haversine_km",
    "ledoit_wolf_shrinkage",
    "load_or_fetch",
    "lorenz_gini_welfare_expr",
    "lorenz_k_sum_expr",
    "pairwise_haversine_matrix",
    "partition_capacity_clusters",
    "sha256_file",
    "solve_pyomo_highs",
    "to_indexed_parameter",
    "to_matrix",
    "verify_solver_agreement",
    "write_dataset_manifest",
]
