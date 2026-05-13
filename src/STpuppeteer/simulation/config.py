"""
Configuration management for STpuppeteer simulations.

This module provides a clean, validated configuration system using dataclasses
with sensible defaults and automatic validation.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict, Union, List, Optional, Any, Tuple
import warnings
import numpy as np


# Floor applied to mu* before Gamma sampling to keep the distribution stable.
# Not exposed in SimulationConfig; can be overridden at the function level.
_MU_FLOOR: float = 1e-4


class ConfigValidationError(ValueError):
    """Raised when a SimulationConfig fails semantic validation."""


def _validate_positive(value: Union[int, float], name: str) -> None:
    """Validate that a value is positive."""
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def _validate_probability(value: float, name: str) -> None:
    """Validate that a value is a valid probability [0, 1]."""
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1], got {value}")


def _normalize_leakage(
    leakage: Union[float, List[float], Dict[str, float]],
    celltype_names: List[str],
    param_name: str = "leakage_by_celltype",
) -> Dict[str, float]:
    """Normalize leakage specification to a per-celltype dict."""
    n = len(celltype_names)
    if isinstance(leakage, (int, float)):
        return {ct: float(leakage) for ct in celltype_names}
    elif isinstance(leakage, list):
        if len(leakage) != n:
            raise ValueError(
                f"{param_name}: list length ({len(leakage)}) must match "
                f"n_celltype ({n})"
            )
        return {ct: float(v) for ct, v in zip(celltype_names, leakage)}
    elif isinstance(leakage, dict):
        return leakage
    else:
        raise TypeError(f"{param_name} must be float, list, or dict")


_MORPHOLOGY_HARDCODED_DEFAULTS: Dict[str, Any] = {
    "mean_area": 24.0,
    "cv_area": 0.5,
    "elongation": 1.2,
    "boundary_noise_apt": 0.1,
    "n_vertices": 12,
    "orientation_mode": "random",
    "orientation_noise": 0.1,
    "orientation_axis": None,
    "expansion_ratio": 1.8,
}


@dataclass
class ProgramSpec:
    """A named gene-expression program with gene loading coefficients.

    The ``loading`` slot defines how strongly each gene is driven by this
    program:

    * **dict** ``{gene_name_or_index: loading_value}`` — sparse; unspecified
      genes have loading 0.  Integer keys are treated as positional gene
      indices; string keys are matched against
      :attr:`SimulationConfig.gene_names`.
    * **ndarray** of shape ``(n_genes,)`` — dense loading vector aligned with
      the gene list in :attr:`SimulationConfig.gene_names`.

    Only non-zero entries affect expression.  Negative loadings are allowed
    and push expression toward :attr:`SimulationConfig.expression_baseline`.

    Examples
    --------
    >>> prog = ProgramSpec(name="TumorProg", loading={"gene_0": 10.0, "gene_1": 8.5})
    >>> prog_dense = ProgramSpec(name="TumorProg", loading=np.array([10.0, 8.5, 0.0]))
    """
    name: str
    loading: Union[Dict[Union[str, int], float], np.ndarray] = field(default_factory=dict)
    description: str = ""


@dataclass
class GeneSpec:
    """Optional per-gene expression override (mu and phi).

    Use only when a specific gene should deviate from the program-model
    prediction — for example, a housekeeping gene that should express at a
    fixed mean regardless of program activation, or a gene with known
    variance from experimental data.

    Attributes
    ----------
    gene_identifier : str or int
        Gene name (matched against :attr:`SimulationConfig.gene_names`) or
        positional index.
    mean_expression : float
        Target mean expression (μ override).  Must be > 0.
    variance : float or None
        Target variance override.  If None, dispersion is computed from the
        program-model curve ``φ = φ₀ · μ^(−α)``.

    Examples
    --------
    Single gene override:

    >>> spec = GeneSpec(gene_identifier="HK1", mean_expression=0.5)

    Group of housekeeping genes at fixed expression:

    >>> specs = GeneSpec.from_group(["HK1", "HK2", "HK3"], mean_expression=0.5)
    """
    gene_identifier: Union[str, int]
    mean_expression: float
    variance: Optional[float] = None

    def __post_init__(self) -> None:
        if self.mean_expression <= 0:
            raise ConfigValidationError(
                f"GeneSpec '{self.gene_identifier}': mean_expression must be > 0, "
                f"got {self.mean_expression}"
            )
        if self.variance is not None and self.variance <= 0:
            raise ConfigValidationError(
                f"GeneSpec '{self.gene_identifier}': variance must be > 0 or None, "
                f"got {self.variance}"
            )

    @classmethod
    def from_group(
        cls,
        identifiers: List[Union[str, int]],
        mean_expression: Union[float, List[float]],
        variance: Optional[Union[float, List[float]]] = None,
    ) -> List["GeneSpec"]:
        """Create a list of GeneSpec objects for a group of genes.

        Parameters
        ----------
        identifiers : list of str or int
            Gene names or positional indices.
        mean_expression : float or list of float
            Shared mean expression (scalar) or one value per gene.
        variance : float, list of float, or None
            Shared variance (scalar), per-gene values, or None (use
            dispersion curve for all genes).

        Returns
        -------
        list of GeneSpec
        """
        n = len(identifiers)
        mus = (
            [float(mean_expression)] * n
            if isinstance(mean_expression, (int, float))
            else [float(v) for v in mean_expression]
        )
        if variance is None or isinstance(variance, (int, float)):
            vars_: List[Optional[float]] = (
                [None] * n if variance is None else [float(variance)] * n
            )
        else:
            vars_ = [None if v is None else float(v) for v in variance]
        if len(mus) != n or len(vars_) != n:
            raise ValueError(
                "mean_expression and variance (if list) must have the "
                "same length as identifiers."
            )
        return [cls(g, m, v) for g, m, v in zip(identifiers, mus, vars_)]


@dataclass
class CellTypeSpec:
    """Per-cell-type parameters for the program-based expression model.

    Attributes
    ----------
    name : str
        Cell type identifier (must match keys in
        ``SimulationConfig.cell_type_specs``).
    n_cells : int or None
        Absolute number of cells of this type.  When all
        ``CellTypeSpec`` objects in a config set ``n_cells``, the config's
        total cell count is derived as the sum.  Takes precedence over
        ``proportion`` when both are provided.
    proportion : float or None
        Fraction of the total cell population (must be > 0 and ≤ 1).
        Used when ``n_cells`` is None; all proportions must sum to 1.0.
    program_activations : dict or list
        Activation values for each program.

        - Dict ``{program_name: activation}`` — sparse; unspecified programs
          default to 0.
        - List of floats — one per program in declaration order; resolved to
          a dict by ``SimulationConfig._validate_program_model()``.

        Activations must be ≥ 0; zero activations are redundant (warns).
    program_variability : dict or list
        Cell-to-cell variability (standard deviation of per-cell activation
        noise) for each program.  Same dict/list convention as
        ``program_activations``.  Controls how much individual cells of this
        type deviate from the mean activation — higher values = more
        heterogeneous cell population.

        Unspecified programs inherit ``variability = 0.1 × activation``
        when activation > 0, else 0.
    """
    name: str
    n_cells: Optional[int] = None
    proportion: Optional[float] = None
    program_activations: Union[Dict[str, float], List[float]] = field(default_factory=dict)
    program_variability: Union[Dict[str, float], List[float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for attr in ("program_activations", "program_variability"):
            val = getattr(self, attr)
            if isinstance(val, list):
                for i, v in enumerate(val):
                    if v < 0:
                        raise ConfigValidationError(
                            f"CellTypeSpec '{self.name}' {attr}[{i}] must be >= 0, got {v}"
                        )
            elif isinstance(val, dict):
                for prog, v in val.items():
                    if v < 0:
                        raise ConfigValidationError(
                            f"CellTypeSpec '{self.name}' {attr}['{prog}'] must be >= 0, got {v}"
                        )
                    if v == 0 and attr == "program_activations":
                        warnings.warn(
                            f"CellTypeSpec '{self.name}' program_activations['{prog}'] = 0. "
                            "Zero activations have no effect; omit them or use a positive value.",
                            UserWarning,
                            stacklevel=2,
                        )
            else:
                raise TypeError(
                    f"CellTypeSpec '{self.name}' {attr} must be dict or list, "
                    f"got {type(val).__name__}"
                )

    def _resolve_from_programs(self, programs: list) -> None:
        """Convert list-form activations/variability to dict using programs declaration order.

        Called by ``SimulationConfig._validate_program_model()``.
        Mutates ``self.program_activations`` and/or ``self.program_variability`` in-place.
        """
        prog_names = [p.name for p in programs]
        D = len(prog_names)
        if isinstance(self.program_activations, list):
            if len(self.program_activations) != D:
                raise ConfigValidationError(
                    f"CellTypeSpec '{self.name}' program_activations list length "
                    f"({len(self.program_activations)}) != number of declared programs ({D})."
                )
            self.program_activations = {
                prog_names[i]: float(v) for i, v in enumerate(self.program_activations)
            }
        if isinstance(self.program_variability, list):
            if len(self.program_variability) != D:
                raise ConfigValidationError(
                    f"CellTypeSpec '{self.name}' program_variability list length "
                    f"({len(self.program_variability)}) != number of declared programs ({D})."
                )
            self.program_variability = {
                prog_names[i]: float(v) for i, v in enumerate(self.program_variability)
            }

    def get_noise_for_program(self, program_name: str) -> float:
        """Return per-cell activation variability (SD) for a program.

        Falls back to ``0.1 × activation`` when not explicitly set.
        """
        if program_name in self.program_variability:
            return self.program_variability[program_name]
        activation = self.program_activations.get(program_name, 0.0)
        return 0.1 * activation if activation > 0 else 0.0


@dataclass
class MorphologySpec:
    """
    Morphological parameters for a cell population.

    All fields default to ``None``, meaning *inherit from the default*.
    Use :meth:`resolve` to obtain a fully-populated spec before passing
    values to geometry routines.  Use :meth:`default` to create a spec
    pre-filled with the standard hard-coded values.

    Examples
    --------
    # Full default spec (all standard values):
    morph = MorphologySpec.default()

    # Partial spec — only overrides mean_area; everything else inherits:
    morph = MorphologySpec(mean_area=120.0)

    # Resolve against a custom default:
    resolved = morph.resolve(default=MorphologySpec(mean_area=80.0, cv_area=0.5))
    # → mean_area=120.0, cv_area=0.5, rest from _MORPHOLOGY_HARDCODED_DEFAULTS
    """
    mean_area:          Optional[float] = None
    cv_area:            Optional[float] = None
    elongation:         Optional[float] = None
    boundary_noise_apt: Optional[float] = None
    n_vertices:         Optional[int]   = None
    orientation_mode:   Optional[str]   = None   # "random", "radial", "tangential", "aligned"
    orientation_noise:  Optional[float] = None   # std in radians
    orientation_axis:   Optional[float] = None   # for "aligned" mode only (None = no axis)
    expansion_ratio:    Optional[float] = None   # cell radius / nucleus radius

    @classmethod
    def default(cls) -> "MorphologySpec":
        """Return a fully-populated spec with the standard hard-coded values."""
        return cls(**_MORPHOLOGY_HARDCODED_DEFAULTS)

    def resolve(self, default: Optional["MorphologySpec"] = None) -> "MorphologySpec":
        """
        Return a fully-populated ``MorphologySpec``.

        ``None`` fields are filled first from *default* (if provided),
        then from :data:`_MORPHOLOGY_HARDCODED_DEFAULTS`.
        """
        from dataclasses import fields as _fields
        kwargs: Dict[str, Any] = {}
        for f in _fields(self):
            val = getattr(self, f.name)
            if val is None:
                if default is not None:
                    fallback = getattr(default, f.name)
                    if fallback is not None:
                        val = fallback
                if val is None:
                    val = _MORPHOLOGY_HARDCODED_DEFAULTS.get(f.name)
            kwargs[f.name] = val
        return MorphologySpec(**kwargs)

    def _validate_basic_params(self) -> None:
        """Validate basic numeric parameters (call after resolve)."""
        _validate_positive(self.mean_area, "mean_area")
        _validate_positive(self.cv_area, "cv_area")
        _validate_positive(self.elongation, "elongation")
        _validate_probability(self.boundary_noise_apt, "boundary_noise_apt")
        _validate_positive(self.n_vertices, "n_vertices")
        _validate_positive(self.expansion_ratio - 1, "expansion_ratio")


@dataclass
class SimulationConfig:
    """
    Configuration for STpuppeteer spatial transcriptomics simulation.

    Cell types, their proportions, and gene expression programs are all
    configured via the ``cell_type_specs`` and ``programs`` fields.

    Parameters
    ----------
    seed : int
        Random seed for reproducibility.
    canvas_size : float
        Side length of the square simulation canvas.
    n_cells : int
        Total number of cells.  Ignored when all ``CellTypeSpec`` entries
        set ``n_cells`` (the total is derived as the sum in that case).
    continuity : float
        Spatial blob size: average proportion of cells each territory seed
        claims.  Higher = larger coherent regions.  Must be in (0, 1].
    fuzziness : float
        Boundary blur between cell-type regions.  0 = sharp, approaches
        1 = completely random.  Must be in [0, 1).
    celltype_morphology : dict
        Per-cell-type ``MorphologySpec`` overrides.
    default_morphology : MorphologySpec
        Fallback morphology used for cell types not listed in
        ``celltype_morphology``.
    programs : list of ProgramSpec
        Gene expression programs.  Each ``ProgramSpec`` carries a ``loading``
        dict/array mapping gene names (or indices) to loading coefficients.
    gene_names : list of str or None
        Ordered gene name list.  Derived automatically from program loadings
        when ``None``.
    gene_specs : list of GeneSpec
        Optional per-gene expression overrides (mu / phi).
    cell_type_specs : dict of str → CellTypeSpec
        Per-cell-type activation, noise, and population-size parameters.
    leakage_by_celltype : float, list, or dict
        Transcript leakage probability per cell type.
    leakage_by_gene : float, list, dict, or None
        Gene-specific leakage probability.
    leak_dist_factor : float
        Multiplier for maximum leakage distance (relative to cell radius).
    total_counts : int or None
        If set, rescales the sampled count matrix to this total.
    expression_baseline : float
        μ₀: constant added to ``W @ z`` before clipping; sets the
        expression floor for all genes (background expression level).
    overdispersion_cv : float
        φ₀: coefficient of variation at unit mean expression (μ* = 1).
        Higher = noisier data at typical expression levels.
        ``φ = φ₀ · μ*^(−α)``
    overdispersion_exponent : float
        α: exponent of the power-law mean–overdispersion curve.
        Controls how rapidly noise decreases as expression rises.
        0 = constant CV across all expression levels; typical values 0.2–0.5.
    overdispersion_jitter : float
        σ of lognormal multiplicative jitter applied to φ per (cell, gene).
        Adds gene-to-gene variation in noise beyond the mean–dispersion curve.
        Default 0 (shot noise from Poisson sampling is sufficient).
    """

    # ========== Random Seed ==========
    seed: int = 42
    canvas_size: float = 200.0

    # ========== Cell/Tissue Structure ==========
    n_cells: int = 100
    continuity: float = 0.2
    fuzziness: float = 0.05
    # celltype_morphology is intentionally kept at SimulationConfig level (not inside
    # CellTypeSpec) because it is a global per-celltype override map that applies at
    # scene-generation time, not a per-cell property.
    celltype_morphology: Dict[str, MorphologySpec] = field(default_factory=dict)
    default_morphology: "MorphologySpec" = field(default_factory=MorphologySpec.default)

    # ========== Program-Based Expression Model ==========
    programs: List[ProgramSpec] = field(default_factory=list)
    gene_names: Optional[List[str]] = None
    gene_specs: List[GeneSpec] = field(default_factory=list)
    cell_type_specs: Dict[str, CellTypeSpec] = field(default_factory=dict)

    # ========== Transcript Behavior ==========
    leakage_by_celltype: Union[Dict[str, float], List[float], float] = 0.1
    leakage_by_gene: Optional[Union[Dict[str, float], List[float], float]] = None
    leak_dist_factor: float = 1.0
    total_counts: Optional[int] = None

    # ========== Dispersion Model ==========
    expression_baseline: float = 0.1    # μ₀: background expression floor added to W @ z
    overdispersion_cv: float = 0.5      # φ₀: CV of noise at unit mean expression
    overdispersion_exponent: float = 0.3  # α: how fast CV drops as expression rises (0 = flat)
    # Shot noise from Poisson sampling is the primary noise source; overdispersion_jitter
    # adds extra gene-to-gene variability in noise and should normally be left at 0.
    overdispersion_jitter: float = 0.0  # σ: lognormal per-gene jitter on φ

    def __post_init__(self):
        """Validate and normalize all parameters after initialization."""
        self._validate_basic_params()
        self._derive_n_cells()
        self._normalize_leakage()
        self._validate_program_model()

    # ------------------------------------------------------------------
    # Derived properties
    # ------------------------------------------------------------------

    @property
    def n_celltype(self) -> int:
        """Number of cell types (derived from cell_type_specs)."""
        return len(self.cell_type_specs)

    @property
    def celltype_names(self) -> List[str]:
        """Ordered list of cell type names."""
        return list(self.cell_type_specs.keys())

    @property
    def celltype_proportion(self) -> Dict[str, float]:
        """Per-cell-type proportions derived from cell_type_specs.

        If all specs have ``n_cells``, returns counts (not fractions) as a
        dict — compatible with ``generate_celltypes()`` which accepts both.
        Otherwise returns fractional proportions summing to 1.0.
        """
        if not self.cell_type_specs:
            return {}
        specs = list(self.cell_type_specs.values())

        # If all specs define n_cells, return those as integer-like counts
        if all(s.n_cells is not None for s in specs):
            return {s.name: float(s.n_cells) for s in specs}

        # Otherwise use proportion field (or equal split for unspecified)
        explicit = {s.name: s.proportion for s in specs if s.proportion is not None}
        missing = [s.name for s in specs if s.proportion is None]
        if missing:
            remaining = 1.0 - sum(v for v in explicit.values())
            remaining = max(remaining, 0.0)
            eq = remaining / len(missing) if missing else 0.0
            for name in missing:
                explicit[name] = eq
        return explicit

    def resolve_gene_names(self) -> List[str]:
        """Return the ordered gene name list, deriving from programs if needed.

        Priority:
        1. ``self.gene_names`` if explicitly set.
        2. String keys from program loadings (first-appearance order).
        3. Auto-generated ``gene_{i}`` names from integer keys / array lengths.
        """
        if self.gene_names:
            return list(self.gene_names)
        names: List[str] = []
        seen: set = set()
        for prog in self.programs:
            loading = prog.loading
            if isinstance(loading, dict):
                for gene_id in loading:
                    if isinstance(gene_id, str) and gene_id not in seen:
                        names.append(gene_id)
                        seen.add(gene_id)
        if names:
            return names
        # Integer-keyed or array-form programs → auto-generate names
        max_idx = -1
        for prog in self.programs:
            loading = prog.loading
            if isinstance(loading, np.ndarray):
                max_idx = max(max_idx, len(loading) - 1)
            elif isinstance(loading, dict):
                for k in loading:
                    if isinstance(k, int):
                        max_idx = max(max_idx, k)
        if max_idx >= 0:
            return [f"gene_{i}" for i in range(max_idx + 1)]
        return []

    @property
    def n_genes(self) -> int:
        """Total number of genes (derived from programs)."""
        return len(self.resolve_gene_names())

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_basic_params(self) -> None:
        """Validate basic numeric parameters."""
        _validate_positive(self.n_cells, "n_cells")
        _validate_positive(self.leak_dist_factor, "leak_dist_factor")
        if not 0 < self.continuity <= 1:
            raise ValueError(f"Continuity must be in (0, 1], got {self.continuity}")
        if not 0 <= self.fuzziness < 1:
            raise ValueError(f"fuzziness must be in [0, 1), got {self.fuzziness}")
        _validate_positive(self.expression_baseline, "expression_baseline")
        _validate_positive(self.overdispersion_cv, "overdispersion_cv")
        if self.overdispersion_exponent < 0:
            raise ValueError(f"overdispersion_exponent must be >= 0, got {self.overdispersion_exponent}")
        if self.overdispersion_jitter < 0:
            raise ValueError(f"overdispersion_jitter must be >= 0, got {self.overdispersion_jitter}")

    def _derive_n_cells(self) -> None:
        """If all CellTypeSpec have n_cells, derive the total and update self.n_cells."""
        if not self.cell_type_specs:
            return
        specs = list(self.cell_type_specs.values())
        if all(s.n_cells is not None for s in specs):
            self.n_cells = sum(s.n_cells for s in specs)

    def _normalize_leakage(self) -> None:
        """Normalize leakage_by_celltype to a per-celltype dict."""
        if not self.cell_type_specs:
            return
        ct_names = self.celltype_names
        self.leakage_by_celltype = _normalize_leakage(
            self.leakage_by_celltype, ct_names, "leakage_by_celltype"
        )
        for ct, prob in self.leakage_by_celltype.items():
            _validate_probability(prob, f"leakage_by_celltype[{ct}]")

    def _validate_program_model(self) -> None:
        """Validate program-based model config."""
        if not self.programs:
            return

        declared_program_names = {p.name for p in self.programs}

        # Resolve list-form CellTypeSpec fields
        for ct_spec in self.cell_type_specs.values():
            ct_spec._resolve_from_programs(self.programs)

        # Collect gene names referenced in program loadings
        gene_names_in_programs: set = set()
        for prog in self.programs:
            loading = prog.loading
            if isinstance(loading, dict):
                for gene_id in loading:
                    if isinstance(gene_id, str):
                        gene_names_in_programs.add(gene_id)

        # Validate gene_names covers all genes in programs (if explicitly provided)
        if self.gene_names:
            gene_name_set = set(self.gene_names)
            missing = gene_names_in_programs - gene_name_set
            if missing:
                raise ConfigValidationError(
                    f"Programs reference gene(s) not in gene_names: {sorted(missing)}"
                )

        # Warn about programs with empty loadings
        for prog in self.programs:
            loading = prog.loading
            has_loading = (
                (isinstance(loading, dict) and len(loading) > 0)
                or (isinstance(loading, np.ndarray) and np.any(loading != 0))
            )
            if not has_loading:
                warnings.warn(
                    f"Program '{prog.name}' has no non-zero gene loadings.",
                    UserWarning,
                    stacklevel=3,
                )

        # Validate CellTypeSpec references
        for ct_name, ct_spec in self.cell_type_specs.items():
            for prog_name, activation in ct_spec.program_activations.items():
                if prog_name not in declared_program_names:
                    raise ConfigValidationError(
                        f"CellTypeSpec '{ct_name}' references undeclared program "
                        f"'{prog_name}'. Declare it in SimulationConfig.programs."
                    )
                if activation < 0:
                    raise ConfigValidationError(
                        f"CellTypeSpec '{ct_name}' program '{prog_name}': "
                        f"activation must be >= 0, got {activation}."
                    )
            for prog_name, noise in ct_spec.program_variability.items():
                if noise < 0:
                    raise ConfigValidationError(
                        f"CellTypeSpec '{ct_name}' program '{prog_name}': "
                        f"noise must be >= 0, got {noise}."
                    )

        # Programs not activated by any cell type
        ct_programs: set = set()
        for ct_spec in self.cell_type_specs.values():
            ct_programs.update(ct_spec.program_activations.keys())
        for prog in self.programs:
            if prog.name not in ct_programs and self.cell_type_specs:
                warnings.warn(
                    f"Program '{prog.name}' is not activated by any cell type.",
                    UserWarning,
                    stacklevel=3,
                )

    # ------------------------------------------------------------------
    # Legacy helper for backward compatibility
    # ------------------------------------------------------------------

    def validate_celltype_proportion(self) -> None:
        """Validate that celltype_proportion is consistent with n_cells."""
        prop = self.celltype_proportion
        if not prop:
            return
        values = list(prop.values())
        total = sum(values)
        if abs(total - 1.0) < 1e-6:
            pass  # proportions
        elif abs(total - self.n_cells) < 1e-6:
            pass  # counts
        else:
            raise ValueError(
                f"celltype_proportion values must sum to 1.0 (proportions) or "
                f"n_cells ({self.n_cells}), got {total}"
            )

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary, excluding internal fields."""
        return {k: v for k, v in asdict(self).items() if not k.startswith("_")}

    def summary(self) -> str:
        """Generate a human-readable summary of the configuration."""
        ct_prop = self.celltype_proportion
        lines = [
            "=" * 60,
            "STpuppeteer Simulation Configuration",
            "=" * 60,
            f"Random Seed: {self.seed}",
            "",
            "Cell/Tissue Structure:",
            f"  Cells: {self.n_cells}",
            f"  Cell types: {self.n_celltype}",
            f"  Cell type distribution: {ct_prop}",
            f"  Spatial continuity: {self.continuity}",
            f"  Boundary fuzziness: {self.fuzziness}",
            f"  Default morphology: {self.default_morphology}",
            "",
            "Gene Expression (Program Model):",
            f"  Programs: {len(self.programs)}",
            f"  Total genes: {self.n_genes}",
            f"  Gene overrides (GeneSpec): {len(self.gene_specs)}",
            f"  Expression baseline (μ₀): {self.expression_baseline}",
            f"  Overdispersion CV (φ₀): {self.overdispersion_cv}",
            f"  Overdispersion exponent (α): {self.overdispersion_exponent}",
            f"  Overdispersion jitter (σ): {self.overdispersion_jitter}",
            "",
            "Transcript Behavior:",
            f"  Leakage by celltype: {self.leakage_by_celltype}",
            f"  Leakage distance factor: {self.leak_dist_factor}",
            "=" * 60,
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"SimulationConfig(n_cells={self.n_cells}, "
            f"n_celltype={self.n_celltype}, n_genes={self.n_genes}, "
            f"seed={self.seed})"
        )

    @classmethod
    def from_defaults(
        cls,
        n_cells: int = 200,
        n_celltype: int = 3,
        n_genes_per_program: int = 20,
        n_hk_genes: int = 50,
        overlap: float = 0.0,
        loading_range: Tuple[float, float] = (5.0, 15.0),
        seed: int = 42,
    ) -> "SimulationConfig":
        """Convenience classmethod — delegates to :func:`default_program_config`.

        Creates a ready-to-run ``SimulationConfig`` with one gene program per
        cell type, optional overlap, and a shared housekeeping program.

        Parameters
        ----------
        n_cells : int
            Total number of cells.
        n_celltype : int
            Number of cell types (one program per type + Universal HK program).
        n_genes_per_program : int
            Marker genes per program.
        n_hk_genes : int
            Housekeeping genes (Universal program, active in all cell types).
        overlap : float
            Fraction of each program's genes shared with the adjacent program.
        loading_range : (float, float)
            (min, max) loading values for gene–program associations.
        seed : int
            Random seed.

        Returns
        -------
        SimulationConfig

        Examples
        --------
        >>> cfg = SimulationConfig.from_defaults(n_cells=500, n_celltype=4)
        >>> sim = SpotlessSimulator(cfg)
        >>> sim.run_full_simulation()
        """
        # Lazy import to avoid circular dependency at module level
        return default_program_config(
            n_cells=n_cells,
            n_celltype=n_celltype,
            n_genes_per_program=n_genes_per_program,
            n_hk_genes=n_hk_genes,
            overlap=overlap,
            loading_range=loading_range,
            seed=seed,
        )


# ---------------------------------------------------------------------------
# Prototype structures (unchanged)
# ---------------------------------------------------------------------------

@dataclass
class PrototypeSpec:
    """
    Template for one spatial pattern within a prototype scene.
    No position — that is assigned at instantiation time.
    """
    pattern: str                            # "cluster", "ring", "chain"
    pattern_params: Dict[str, Any] = field(default_factory=dict)
    cell_type_composition: Optional[Dict[str, float]] = None
    morphology: MorphologySpec = field(default_factory=MorphologySpec.default)
    n_cells: int = 30
    spatial_bias: Optional[Dict[str, Dict]] = None

    def __post_init__(self):
        if self.cell_type_composition:
            total = sum(self.cell_type_composition.values())
            if abs(total - 1.0) > 1e-6:
                raise ValueError(
                    f"cell_type_composition must sum to 1.0, got {total}"
                )
        valid_patterns = {"cluster", "ring", "chain"}
        if self.pattern not in valid_patterns:
            raise ValueError(f"pattern must be one of {valid_patterns}")


@dataclass
class PrototypeScene:
    """
    Groups multiple PrototypeSpecs that share a center and prototype_id.
    Acts as a template — instantiated many times with different positions.
    """
    name: str
    specs: List[PrototypeSpec]

    scale_range: tuple = (0.5, 1.5)
    orientation_range: tuple = (0, 2 * np.pi)

    def sample_instance(
        self,
        center: np.ndarray,
        seed: Optional[int] = None
    ) -> "PrototypeSceneInstance":
        rng = np.random.default_rng(seed)
        scale = rng.uniform(*self.scale_range)
        orientation_offset = rng.uniform(*self.orientation_range)
        return PrototypeSceneInstance(
            scene=self,
            center=center,
            scale=scale,
            orientation_offset=orientation_offset,
            seed=seed
        )


@dataclass
class PrototypeSpecInstance:
    """One realization of a PrototypeSpec at a specific location."""
    spec: PrototypeSpec
    center: np.ndarray
    scale: float = 1.0
    orientation_offset: float = 0.0
    prototype_id: int = 1
    seed: Optional[int] = None


@dataclass
class PrototypeSceneInstance:
    """One realization of a PrototypeScene at a specific location."""
    scene: PrototypeScene
    center: np.ndarray
    scale: float = 1.0
    orientation_offset: float = 0.0
    prototype_id: int = 1
    seed: Optional[int] = None

    def to_spec_instances(self) -> List["PrototypeSpecInstance"]:
        """Decompose scene into individual spec instances sharing the same center."""
        return [
            PrototypeSpecInstance(
                spec=spec,
                center=self.center,
                scale=self.scale,
                orientation_offset=self.orientation_offset,
                prototype_id=self.prototype_id,
                seed=self.seed,
            )
            for spec in self.scene.specs
        ]


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------

def make_gene_programs(
    n_programs: int,
    n_genes_per_program: Union[int, float, List[int]] = 20,
    total_genes: Optional[int] = None,
    gene_names: Optional[List[str]] = None,
    overlap: float = 0.0,
    loading_range: Tuple[float, float] = (5.0, 15.0),
    program_names: Optional[List[str]] = None,
    n_hk_genes: int = 0,
    hk_loading: float = 5.0,
    seed: Optional[int] = None,
) -> Tuple[List[ProgramSpec], List[str]]:
    """Build ``ProgramSpec`` objects and the corresponding gene name list.

    This is the recommended way to define the gene loading matrix.  Each
    ``ProgramSpec`` returned carries a ``loading`` dict mapping gene names to
    loading coefficients.  Pair the result with :func:`make_celltype_specs`
    and pass both to :class:`SimulationConfig`.

    Parameters
    ----------
    n_programs : int
        Number of gene expression programs to create.
    n_genes_per_program : int, float, or list of int
        Genes per program.  Rules:

        * ``int`` — same count for every program.
        * ``float`` in (0, 1] — fraction of ``total_genes``
          (``total_genes`` must be provided).
        * ``list`` — per-program counts; length must equal ``n_programs``.
    total_genes : int, optional
        Required when ``n_genes_per_program`` is a float fraction.
    gene_names : list of str, optional
        Custom gene names.  Length must be ≥ total unique genes generated.
        Auto-generates ``gene_{i}`` names when ``None``.
    overlap : float
        Fraction of each program's genes that also load on adjacent programs
        (non-cyclic neighbour sharing).  0.0 = fully exclusive; must be in
        [0, 1).
    loading_range : (float, float)
        (min, max) for uniform-random gene loadings.
    program_names : list of str, optional
        Explicit program names.  Auto-generates ``Program_{i}`` when ``None``.
    n_hk_genes : int
        Number of housekeeping genes appended, all loading on a shared
        ``"Universal"`` program added automatically when ``n_hk_genes > 0``.
    hk_loading : float
        Loading value for housekeeping genes on the Universal program.
    seed : int, optional
        Random seed for loading value sampling.

    Returns
    -------
    programs : list of ProgramSpec
        Each program carries a ``loading`` dict ``{gene_name: loading_value}``.
    gene_names_out : list of str
        Ordered gene name list (use as ``SimulationConfig.gene_names``).

    Examples
    --------
    >>> programs, gene_names = make_gene_programs(
    ...     n_programs=3,
    ...     n_genes_per_program=20,
    ...     overlap=0.1,
    ...     loading_range=(5.0, 15.0),
    ...     n_hk_genes=50,
    ... )
    >>> ct_specs = make_celltype_specs(
    ...     cell_types=["Tcell", "Bcell", "Myeloid"],
    ...     proportions=[0.4, 0.3, 0.3],
    ...     program_names=[p.name for p in programs],
    ... )
    >>> cfg = SimulationConfig(
    ...     n_cells=300,
    ...     programs=programs,
    ...     gene_names=gene_names,
    ...     cell_type_specs=ct_specs,
    ... )
    """
    if not isinstance(n_programs, int) or n_programs < 1:
        raise ValueError(f"n_programs must be a positive integer, got {n_programs}")
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    if loading_range[0] <= 0 or loading_range[1] < loading_range[0]:
        raise ValueError(f"loading_range must satisfy 0 < min <= max, got {loading_range}")

    rng = np.random.default_rng(seed)

    # Resolve n_genes_per_program to a list of ints
    if isinstance(n_genes_per_program, list):
        if len(n_genes_per_program) != n_programs:
            raise ValueError(
                f"n_genes_per_program list length ({len(n_genes_per_program)}) "
                f"must equal n_programs ({n_programs})"
            )
        n_per_prog: List[int] = [int(x) for x in n_genes_per_program]
    elif isinstance(n_genes_per_program, float):
        if not 0.0 < n_genes_per_program <= 1.0:
            raise ValueError(
                "When n_genes_per_program is a float it must be a fraction in (0, 1]."
            )
        if total_genes is None:
            raise ValueError("total_genes is required when n_genes_per_program is a fraction.")
        n_per_prog = [max(1, round(total_genes * n_genes_per_program))] * n_programs
    else:
        n_per_prog = [int(n_genes_per_program)] * n_programs

    # Program names
    if program_names is None:
        program_names = [f"Program_{i}" for i in range(n_programs)]
    elif len(program_names) != n_programs:
        raise ValueError(
            f"program_names length ({len(program_names)}) must equal n_programs ({n_programs})"
        )

    # Build gene name list and per-program loading dicts
    gene_counter = 0
    gene_names_out: List[str] = []
    prog_loadings: List[Dict[str, float]] = [{} for _ in range(n_programs)]
    prog_gene_ranges: List[Tuple[int, int]] = []

    for prog_idx in range(n_programs):
        start = len(gene_names_out)
        for _ in range(n_per_prog[prog_idx]):
            gname = (
                gene_names[gene_counter]
                if gene_names is not None
                else f"gene_{gene_counter}"
            )
            loading = float(rng.uniform(loading_range[0], loading_range[1]))
            prog_loadings[prog_idx][gname] = loading
            gene_names_out.append(gname)
            gene_counter += 1
        prog_gene_ranges.append((start, len(gene_names_out)))

    # Overlap: add secondary loadings to adjacent programs (non-cyclic)
    if overlap > 0.0 and n_programs > 1:
        for i in range(n_programs - 1):
            s_i, e_i = prog_gene_ranges[i]
            prog_i_gene_names = gene_names_out[s_i:e_i]
            n_shared = max(0, round(len(prog_i_gene_names) * overlap))
            if n_shared > 0:
                shared_indices = rng.choice(
                    len(prog_i_gene_names),
                    size=min(n_shared, len(prog_i_gene_names)),
                    replace=False,
                )
                for idx in shared_indices:
                    sec_loading = float(rng.uniform(loading_range[0], loading_range[1]))
                    prog_loadings[i + 1][prog_i_gene_names[idx]] = sec_loading

    # Build ProgramSpec objects
    programs: List[ProgramSpec] = [
        ProgramSpec(
            name=program_names[i],
            loading=prog_loadings[i],
            description=f"Gene expression program {program_names[i]}",
        )
        for i in range(n_programs)
    ]

    # Housekeeping genes
    if n_hk_genes > 0:
        hk_loading_dict: Dict[str, float] = {}
        for j in range(n_hk_genes):
            gname = (
                gene_names[gene_counter]
                if gene_names is not None
                else f"hk_{j}"
            )
            hk_loading_dict[gname] = float(hk_loading)
            gene_names_out.append(gname)
            gene_counter += 1
        programs.append(
            ProgramSpec(
                name="Universal",
                loading=hk_loading_dict,
                description="Shared housekeeping program",
            )
        )

    return programs, gene_names_out


def make_celltype_specs(
    cell_types: List[str],
    n_cells: Optional[Union[int, List[int]]] = None,
    proportions: Optional[Union[float, List[float]]] = None,
    program_names: Optional[List[str]] = None,
    # Option A: full activation matrix (n_celltypes × n_programs)
    activation_matrix: Optional[np.ndarray] = None,
    variability_fraction: float = 0.1,
    # Option B: one primary program per cell type (round-robin), rest background
    background_activation: float = 0.05,
    primary_activation: float = 1.0,
    seed: Optional[int] = None,
) -> Dict[str, CellTypeSpec]:
    """Build a ``CellTypeSpec`` dict for multiple cell types.

    Two ways to specify how cell types activate gene programs:

    **Option A — activation matrix:**  Pass an ``activation_matrix`` of
    shape ``(n_celltypes, n_programs)``.  Row *i* gives the activation
    vector for cell type ``cell_types[i]``.

    **Option B — structured specification (default):**  Cell type *i* is
    assigned as the primary activator of program ``i % n_programs``
    (round-robin) with ``primary_activation``; all other programs get
    ``background_activation``.  Requires ``program_names``.

    Parameters
    ----------
    cell_types : list of str
        Names of all cell types to configure.
    n_cells : int or list of int, optional
        Absolute cell counts.  Single int = same count for all cell types;
        list = per-type counts.  Mutually exclusive with ``proportions``.
    proportions : float or list of float, optional
        Fractional proportions.  Single float = same proportion for all
        (will be normalised to sum to 1); list = per-type fractions.
        Mutually exclusive with ``n_cells``.
    program_names : list of str, optional
        Ordered program names used in Option B.  Required when
        ``activation_matrix`` is not provided and programs have names other
        than the auto-generated ``"Program_0"``, etc.
    activation_matrix : ndarray of shape (n_celltypes, n_programs), optional
        Option A: explicit per-cell-type activation vectors.
    variability_fraction : float
        Per-cell activation variability SD = ``variability_fraction × activation``
        for each active program.  Controls cell-to-cell heterogeneity within
        each cell type.  Applied in both options.
    background_activation : float
        Option B: activation for programs that are *not* primary for a cell
        type.  Set to 0 for fully exclusive programs.
    primary_activation : float
        Option B: activation for the primary program of each cell type.
    seed : int, optional
        Reserved for future stochastic extensions.

    Returns
    -------
    dict of str → CellTypeSpec

    Examples
    --------
    Equal proportions, round-robin programs:

    >>> programs, gene_names = make_gene_programs(n_programs=3, n_genes_per_program=20)
    >>> ct_specs = make_celltype_specs(
    ...     cell_types=["ct_0", "ct_1", "ct_2"],
    ...     proportions=[1/3, 1/3, 1/3],
    ...     program_names=[p.name for p in programs],
    ... )

    Explicit cell counts + activation matrix:

    >>> A = np.array([[1.0, 0.05], [0.05, 1.0]])  # 2 cell types × 2 programs
    >>> ct_specs = make_celltype_specs(
    ...     cell_types=["Tumor", "Tcell"],
    ...     n_cells=[200, 100],
    ...     program_names=["TumorProg", "TcellProg"],
    ...     activation_matrix=A,
    ... )
    """
    n_ct = len(cell_types)
    if n_ct == 0:
        raise ValueError("cell_types must be non-empty.")
    if n_cells is not None and proportions is not None:
        raise ValueError("Provide only one of n_cells or proportions, not both.")

    # Resolve per-type cell counts / proportions
    ct_n_cells: List[Optional[int]] = [None] * n_ct
    ct_proportions: List[Optional[float]] = [None] * n_ct

    if n_cells is not None:
        if isinstance(n_cells, int):
            ct_n_cells = [n_cells] * n_ct
        else:
            if len(n_cells) != n_ct:
                raise ValueError(
                    f"n_cells list length ({len(n_cells)}) must match "
                    f"len(cell_types) ({n_ct})."
                )
            ct_n_cells = [int(v) for v in n_cells]

    if proportions is not None:
        if isinstance(proportions, (int, float)):
            raw = [float(proportions)] * n_ct
        else:
            if len(proportions) != n_ct:
                raise ValueError(
                    f"proportions list length ({len(proportions)}) must match "
                    f"len(cell_types) ({n_ct})."
                )
            raw = [float(v) for v in proportions]
        total = sum(raw)
        ct_proportions = [v / total for v in raw]  # normalise

    # Resolve activation matrix
    if activation_matrix is not None:
        act_arr = np.asarray(activation_matrix, dtype=float)
        if act_arr.shape[0] != n_ct:
            raise ValueError(
                f"activation_matrix has {act_arr.shape[0]} rows but "
                f"len(cell_types) = {n_ct}."
            )
        n_prog = act_arr.shape[1]
        if program_names is None:
            prog_names_used = [f"Program_{d}" for d in range(n_prog)]
        else:
            if len(program_names) != n_prog:
                raise ValueError(
                    f"program_names length ({len(program_names)}) must match "
                    f"activation_matrix columns ({n_prog})."
                )
            prog_names_used = program_names
    else:
        # Option B: round-robin primary program assignment
        if program_names is None:
            raise ValueError(
                "program_names is required when activation_matrix is not provided."
            )
        prog_names_used = program_names
        n_prog = len(program_names)
        act_arr = np.full((n_ct, n_prog), background_activation)
        for i in range(n_ct):
            act_arr[i, i % n_prog] = primary_activation

    specs: Dict[str, CellTypeSpec] = {}
    for i, ct_name in enumerate(cell_types):
        activations = {
            prog_names_used[d]: float(act_arr[i, d])
            for d in range(act_arr.shape[1])
            if act_arr[i, d] != 0.0
        }
        variability = {
            prog: float(act) * variability_fraction
            for prog, act in activations.items()
            if act > 0
        }
        specs[ct_name] = CellTypeSpec(
            name=ct_name,
            n_cells=ct_n_cells[i],
            proportion=ct_proportions[i],
            program_activations=activations,
            program_variability=variability,
        )

    return specs

def default_program_config(
    n_cells: int = 200,
    n_celltype: int = 3,
    n_genes_per_program: int = 20,
    n_hk_genes: int = 50,
    overlap: float = 0.0,
    loading_range: Tuple[float, float] = (5.0, 15.0),
    seed: int = 42,
) -> "SimulationConfig":
    """Create a ready-to-run ``SimulationConfig`` using the program-based gene model.

    Parameters
    ----------
    n_cells : int
        Total number of cells.
    n_celltype : int
        Number of cell types (one program per type, plus a Universal HK program).
    n_genes_per_program : int
        Marker genes per program.
    n_hk_genes : int
        Housekeeping genes (Universal program, active in all cell types).
    overlap : float
        Fraction of each program's genes with secondary loadings on the
        adjacent program.
    loading_range : (float, float)
        (min, max) loading values for gene–program associations.
    seed : int
        Random seed.

    Returns
    -------
    SimulationConfig

    Examples
    --------
    >>> cfg = default_program_config(n_cells=500, n_celltype=4)
    >>> sim = SpotlessSimulator(cfg)
    >>> sim.run_full_simulation()
    """
    cell_type_names = [f"ct_{i}" for i in range(n_celltype)]

    programs, gene_names_out = make_gene_programs(
        n_programs=n_celltype,
        n_genes_per_program=n_genes_per_program,
        overlap=overlap,
        loading_range=loading_range,
        n_hk_genes=n_hk_genes,
        seed=seed,
    )
    prog_names = [p.name for p in programs]

    ct_specs = make_celltype_specs(
        cell_types=cell_type_names,
        proportions=[1.0 / n_celltype] * n_celltype,
        program_names=prog_names,
    )

    return SimulationConfig(
        n_cells=n_cells,
        seed=seed,
        programs=programs,
        gene_names=gene_names_out,
        cell_type_specs=ct_specs,
        expression_baseline=0.05,
        overdispersion_cv=0.5,
        overdispersion_exponent=0.3,
        overdispersion_jitter=0.0,
    )


# Backward compatibility aliases
SpotlessConfig = SimulationConfig
