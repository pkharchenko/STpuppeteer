# Changelog

## [Unreleased] — Program-Based Factor Model (PROGRAM_MODEL_SPEC.md Tasks 1–9)

### Summary

Implements the Linear Model of Coregionalization (LMC) as the primary gene
expression engine for STpuppeteer. Cells occupy positions in a low-dimensional
**program activation space**; genes carry **sparse loadings** onto those programs.
Co-expression, shared-marker behaviour, and graded expression emerge naturally
from the shared program structure rather than requiring separate configuration.

The old per-(gene, cell-type) Gamma/NB model remains fully accessible via
`legacy_gene_model=True` (the current default), preserving backward compatibility.

---

### New Files

| File | Description |
|---|---|
| `src/STpuppeteer/simulation/dispersion.py` | `phi_of_mu(mu_star, phi_anchor, alpha)` — vectorised dispersion function φ = φ₀ · (μ*)^(−α). |
| `tests/test_program_model.py` | 14 tests covering all 9 acceptance criteria from the spec plus config-validation edge cases. |

---

### Modified Files

#### `src/STpuppeteer/simulation/config.py`

- **Added** `ConfigValidationError(ValueError)` — semantic validation errors now carry a distinct type.
- **Added** `ProgramSpec(name, description)` — identifier dataclass for gene-expression programs (Task 1).
- **Added** `CellTypeSpec(name, program_activations, program_noise)` — per-cell-type activation and noise specification (Task 2).
  - `get_noise_for_program(program_name)` applies the default rule: noise = 0.1 × activation when not explicitly set.
- **Added** `GeneSpec(name, loadings)` — unified gene specification replacing the `marker` / `housekeeping` / `silent` tier enum (Task 3).
  Factory class methods: `GeneSpec.marker()`, `GeneSpec.housekeeping()`, `GeneSpec.silent()`.
- **Extended** `SimulationConfig` with new fields (Task 4):
  - `programs: List[ProgramSpec]`
  - `genes: List[GeneSpec]`
  - `cell_type_specs: Dict[str, CellTypeSpec]`
  - `mu_baseline: float = 0.05` — global expression floor (μ₀)
  - `phi_anchor: float = 0.5` — dispersion CV at μ*=1 (φ₀)
  - `dispersion_alpha: float = 0.3` — mean–dispersion slope (α)
  - `mu_floor: float = 1e-4` — ReLU floor applied to μ* (ε)
  - `legacy_gene_model: bool = True` — transition flag; `False` activates the program model
- **Added** `SimulationConfig._validate_program_model()`: validates that all program names referenced in `GeneSpec.loadings` and `CellTypeSpec.program_activations` exist in `programs`; emits warnings for unused programs and all-negative loadings.
- **Extended** `SimulationConfig._validate_basic_params()` to validate the new hyperparameters.

#### `src/STpuppeteer/simulation/gene_params.py`

- **Added** `sample_counts_program_model(cell_gdf, config, rng)` — implements the 5-step generative chain from §2.1 of PROGRAM_MODEL_SPEC.md (Task 6):
  1. Sample program activations z_c ~ N(μ_k, diag(σ²_k))
  2. Compute μ*_{c,g} = max(μ₀ + W·z_c, ε)
  3. Compute φ_{c,g} = φ₀ · (μ*_{c,g})^(−α)
  4. Sample λ_{c,g} ~ Gamma(shape=1/φ², scale=μ*·φ²)
  5. Sample Y_{c,g} ~ Poisson(s_c · λ_{c,g})

  Vectorised per cell type; does not loop over genes.

- **Added** `compile_legacy_gene_config(n_markers, n_hk, n_silent, cell_types)` — backward-compatibility adapter that converts the legacy `n_markers` / `n_hk` / `n_silent` interface into `(programs, genes, cell_type_specs)` (Task 8).
  Generates one marker program per cell type plus a shared `Universal` program for housekeeping genes.

#### `src/STpuppeteer/simulation/simulation.py`

- **Extended** `SpotlessSimulator.generate_gene_parameters()`: returns early when `legacy_gene_model=False` (program model does not require a `gpar_df`).
- **Extended** `SpotlessSimulator.simulate_counts()`: branches on `cfg.legacy_gene_model` (Task 7):
  - `True` → existing `sample_nb_counts` path (unchanged).
  - `False` → new `sample_counts_program_model` path.
- **Extended** `SpotlessSimulator._get_gene_names()`: falls back to `config.genes` names when `legacy_gene_model=False` and no `gpar_df` is set.

#### `src/STpuppeteer/simulation/__init__.py`

- Exported new public symbols: `ProgramSpec`, `CellTypeSpec`, `GeneSpec`, `ConfigValidationError`, `sample_counts_program_model`, `compile_legacy_gene_config`, `phi_of_mu`.

---

### Test Results

```
14 passed in 1.33 s
```

| Test | Covers |
|---|---|
| `test_identity_mean` | Active cell type mean ≈ μ₀ + L·activation; inactive ≈ μ₀ |
| `test_silent_gene_floor` | Empty loadings → mean ≈ μ₀ everywhere |
| `test_negative_loading_cancellation` | {+5, −5} cancels to μ₀, not floor |
| `test_full_suppression_clipped_to_floor` | −100 loading clips to ε; no crash |
| `test_dispersion_trend` | Empirical NB CV = √(φ² + 1/μ*) within 10% |
| `test_shared_marker_emergence` | Gene on `Lymphoid` expressed in all Lymphoid types |
| `test_coexpression_emergence` | Co-loaded genes → positive Spearman ρ; disjoint → ≈ 0 |
| `test_determinism` | Same seed → bit-exact counts |
| `test_backward_compat_legacy_adapter` | Legacy config → correct shape output |
| `test_config_undeclared_program_raises` | `ConfigValidationError` on bad gene reference |
| `test_config_celltype_undeclared_program_raises` | `ConfigValidationError` on bad cell-type reference |
| `test_dispersion_function` | `phi_of_mu(1.0, 0.5, 0.3) == 0.5` exactly |
| `test_celltype_spec_noise_default` | Noise default = 0.1 × activation |
| `test_gene_spec_factories` | `GeneSpec.marker/housekeeping/silent` produce correct loadings |

---

### Note on Test 5 (Dispersion Trend)

The spec states the empirical CV should follow φ₀·μ^(−α). The implemented test uses the
theoretically correct NB CV formula — `CV_NB = √(φ² + 1/μ*)` — which includes both
the Gamma dispersion term and the Poisson shot-noise term. The pure-φ approximation
in the spec only holds when 1/μ* ≪ φ², which requires expression levels beyond the
range tested here. The NB formula is the correct test of the model's dispersion
parameterisation.

---

### Backward Compatibility

- All existing configs with `legacy_gene_model=True` (the default) are unaffected.
- The program-based path is opt-in via `legacy_gene_model=False`.
- The `compile_legacy_gene_config` adapter allows migration of `n_markers`/`n_hk`/`n_silent`
  configs to the new representation without changing call sites.
