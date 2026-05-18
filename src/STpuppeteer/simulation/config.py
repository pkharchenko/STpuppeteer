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

    @classmethod
    def from_loading_matrix(
        cls,
        W: np.ndarray,
        program_names: List[str],
        gene_names: List[str],
        *,
        row_is_program: bool = True,
        descriptions: Optional[List[str]] = None,
    ) -> List["ProgramSpec"]:
        """Build a list of ``ProgramSpec`` objects from a dense loading matrix.

        Parameters
        ----------
        W : ndarray
            Loading matrix.  Interpreted as ``(n_programs, n_genes)`` when
            ``row_is_program=True`` (default), or ``(n_genes, n_programs)``
            when ``False`` (standard G × D convention — will be transposed).
        program_names : list of str
            Program names in row order (after any transposition).
        gene_names : list of str
            Gene names in column order.
        row_is_program : bool
            ``True`` (default) when rows correspond to programs (n_programs × n_genes).
            ``False`` when rows correspond to genes (n_genes × n_programs, i.e. G × D).
        descriptions : list of str, optional
            Per-program description strings.  Defaults to empty strings.

        Returns
        -------
        list of ProgramSpec
            One ``ProgramSpec`` per row (program) with a sparse ``loading`` dict
            containing only non-zero entries.

        Examples
        --------
        >>> W = np.array([[10.0, 8.5, 0.0], [0.0, 5.0, 7.0]])
        >>> programs = ProgramSpec.from_loading_matrix(W, ["P0", "P1"], ["g0", "g1", "g2"])
        """
        arr = np.asarray(W, dtype=float)
        if not row_is_program:
            arr = arr.T  # now (n_programs, n_genes)
        n_prog, n_genes = arr.shape
        if len(program_names) != n_prog:
            raise ValueError(
                f"program_names length ({len(program_names)}) != matrix rows ({n_prog})"
            )
        if len(gene_names) != n_genes:
            raise ValueError(
                f"gene_names length ({len(gene_names)}) != matrix columns ({n_genes})"
            )
        if descriptions is None:
            descriptions = [""] * n_prog
        return [
            cls(
                name=program_names[i],
                loading={gene_names[g]: float(arr[i, g]) for g in range(n_genes) if arr[i, g] != 0.0},
                description=descriptions[i],
            )
            for i in range(n_prog)
        ]


@dataclass
class GeneSpec:
    """Optional per-gene expression override (mu and phi).

    Use only when a specific gene should deviate from the program-model
    prediction — for example, a housekeeping gene that should express at a
    fixed mean regardless of program activation, or a gene with known
     coefficient of variation from experimental data.

    Attributes
    ----------
    gene_identifier : str or int
        Gene name (matched against :attr:`SimulationConfig.gene_names`) or
        positional index.
    mean_expression : float
        Target mean expression (μ override).  Must be > 0.
    coef_var : float or None
        Target coefficient of variation override.  If None, dispersion is computed from the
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
    coef_var: Optional[float] = None

    def __post_init__(self) -> None:
        if self.mean_expression <= 0:
            raise ConfigValidationError(
                f"GeneSpec '{self.gene_identifier}': mean_expression must be > 0, "
                f"got {self.mean_expression}"
            )
        if self.coef_var is not None and self.coef_var <= 0:
            raise ConfigValidationError(
                f"GeneSpec '{self.gene_identifier}': coef_var must be > 0 or None, "
                f"got {self.coef_var}"
            )

    @classmethod
    def from_group(
        cls,
        identifiers: List[Union[str, int]],
        mean_expression: Union[float, List[float]],
        coef_var: Optional[Union[float, List[float]]] = None,
    ) -> List["GeneSpec"]:
        """Create a list of GeneSpec objects for a group of genes.

        Parameters
        ----------
        identifiers : list of str or int
            Gene names or positional indices.
        mean_expression : float or list of float
            Shared mean expression (scalar) or one value per gene.
        coef_var : float, list of float, or None
            Shared coefficient of variates (scalar), per-gene values, or None (use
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
        if coef_var is None or isinstance(coef_var, (int, float)):
            cvs_: List[Optional[float]] = (
                [None] * n if coef_var is None else [float(coef_var)] * n
            )
        else:
            cvs_ = [None if v is None else float(v) for v in coef_var]
        if len(mus) != n or len(cvs_) != n:
            raise ValueError(
                "mean_expression and coef_var (if list) must have the "
                "same length as identifiers."
            )
        return [cls(g, m, v) for g, m, v in zip(identifiers, mus, cvs_)]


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
    # NOTE: Is this a reasonable way to default it? Should we keep it
    def get_noise_for_program(self, program_name: str) -> float:
        """Return per-cell activation variability (SD) for a program.

        Falls back to ``0.1 × activation`` when not explicitly set.
        """
        if program_name in self.program_variability:
            return self.program_variability[program_name]
        activation = self.program_activations.get(program_name, 0.0)
        return 0.1 * activation if activation > 0 else 0.0

    @classmethod
    def from_activation_matrix(
        cls,
        A: np.ndarray,
        celltype_names: List[str],
        program_names: List[str],
        S: Optional[np.ndarray] = None,
        variability_fraction: float = 0.1,
        n_cells: Optional[List[int]] = None,
        proportions: Optional[List[float]] = None,
    ) -> Dict[str, "CellTypeSpec"]:
        """Build a ``CellTypeSpec`` dict from activation (and optionally variability) matrices.

        Parameters
        ----------
        A : ndarray of shape (n_celltypes, n_programs)
            Activation matrix.  ``A[k, d]`` is the mean activation of program
            ``d`` in cell type ``k``.  Entries of 0 are treated as inactive
            (silently omitted from ``program_activations``).
        celltype_names : list of str
            Cell type names in row order.
        program_names : list of str
            Program names in column order.
        S : ndarray of shape (n_celltypes, n_programs), optional
            Variability (SD) matrix.  If ``None``, defaults to
            ``variability_fraction * A`` element-wise.
        variability_fraction : float
            Used to compute default ``S`` when ``S`` is not provided.
        n_cells : list of int, optional
            Absolute cell counts per cell type.  Mutually exclusive with
            ``proportions``.
        proportions : list of float, optional
            Fractional proportions per cell type.  Mutually exclusive with
            ``n_cells``.

        Returns
        -------
        dict of str → CellTypeSpec

        Examples
        --------
        >>> A = np.array([[1.0, 0.05], [0.05, 1.0]])
        >>> specs = CellTypeSpec.from_activation_matrix(A, ["Tumor", "Tcell"], ["TumorP", "TcellP"])
        """
        A = np.asarray(A, dtype=float)
        K, D = A.shape
        if len(celltype_names) != K:
            raise ValueError(
                f"celltype_names length ({len(celltype_names)}) != A rows ({K})"
            )
        if len(program_names) != D:
            raise ValueError(
                f"program_names length ({len(program_names)}) != A columns ({D})"
            )
        if S is None:
            S_arr = A * variability_fraction
        else:
            S_arr = np.asarray(S, dtype=float)
            if S_arr.shape != (K, D):
                raise ValueError(f"S must have shape ({K}, {D}), got {S_arr.shape}")

        if n_cells is not None and proportions is not None:
            raise ValueError("Provide only one of n_cells or proportions, not both.")

        specs: Dict[str, "CellTypeSpec"] = {}
        for k, ct_name in enumerate(celltype_names):
            activations = {
                program_names[d]: float(A[k, d])
                for d in range(D)
                if A[k, d] != 0.0
            }
            variability = {
                program_names[d]: float(S_arr[k, d])
                for d in range(D)
                if A[k, d] != 0.0
            }
            specs[ct_name] = cls(
                name=ct_name,
                n_cells=n_cells[k] if n_cells is not None else None,
                proportion=proportions[k] if proportions is not None else None,
                program_activations=activations,
                program_variability=variability,
            )
        return specs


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
    # Further development: Merge celltype_morphology into CellTypeSpec? (lower priority, future plan)
    celltype_morphology: Dict[str, MorphologySpec] = field(default_factory=dict)
    default_morphology: "MorphologySpec" = field(default_factory=MorphologySpec.default)

    # ========== Program-Based Expression Model ==========
    programs: List[ProgramSpec] = field(default_factory=list)
    gene_names: Optional[List[str]] = None
    gene_specs: Optional[List[GeneSpec]] = field(default_factory=list)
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
    # NOTE: overdispersion_jitter adds extra gene-to-gene variability in noise and should normally be left at 0.
    overdispersion_jitter: float = 0.0  # σ: lognormal per-gene jitter on φ

    def __post_init__(self):
        """Validate and normalize all parameters after initialization."""
        self._validate_basic_params()
        self._derive_n_cells()
        self._normalize_leakage()
        self._validate_program_model()
        self._compute_cached_arrays()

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

    @property
    def program_names(self) -> List[str]:
        """Ordered list of program names (canonical ordering for cached matrices)."""
        return [p.name for p in self.programs]

    # ------------------------------------------------------------------
    # Cached matrix arrays (pre-computed after validation)
    # ------------------------------------------------------------------

    def _compute_cached_arrays(self) -> None:
        """Pre-compute W, A, S matrices and GeneSpec override vectors.

        Called at the end of __post_init__.  Results are stored as private
        attributes:

        _W : ndarray (G, D)  — gene loading matrix
        _A : ndarray (K, D)  — celltype activation matrix
        _S : ndarray (K, D)  — celltype variability matrix
        _gene_mu_overrides  : ndarray (G,)  — NaN where no GeneSpec override
        _gene_phi_overrides : ndarray (G,)  — NaN where no GeneSpec override
        """
        from .utils import build_loading_matrix

        gene_names = self.resolve_gene_names()
        G = len(gene_names)
        D = len(self.programs)
        K = len(self.cell_type_specs)
        prog_to_idx: Dict[str, int] = {p.name: i for i, p in enumerate(self.programs)}

        # W: loading matrix (G × D)
        if D > 0 and G > 0:
            self._W: np.ndarray = build_loading_matrix(self.programs, gene_names)
        else:
            self._W = np.zeros((G, D), dtype=float)

        # A and S: activation and variability matrices (K × D)
        self._A: np.ndarray = np.zeros((K, D), dtype=float)
        self._S: np.ndarray = np.zeros((K, D), dtype=float)
        for k, (ct_name, ct_spec) in enumerate(self.cell_type_specs.items()):
            for prog_name, act in ct_spec.program_activations.items():
                if prog_name in prog_to_idx:
                    d = prog_to_idx[prog_name]
                    self._A[k, d] = act
                    self._S[k, d] = ct_spec.get_noise_for_program(prog_name)

        # GeneSpec override vectors (G,) — NaN where no override
        self._gene_mu_overrides: np.ndarray = np.full(G, np.nan)
        self._gene_phi_overrides: np.ndarray = np.full(G, np.nan)
        if self.gene_specs:
            gene_to_idx: Dict[str, int] = {name: i for i, name in enumerate(gene_names)}
            for gs in self.gene_specs:
                gid = gs.gene_identifier
                if isinstance(gid, str):
                    idx = gene_to_idx.get(gid)
                elif isinstance(gid, int) and 0 <= gid < G:
                    idx = gid
                else:
                    idx = None
                if idx is not None:
                    self._gene_mu_overrides[idx] = gs.mean_expression
                    if gs.coef_var is not None:
                        self._gene_phi_overrides[idx] = gs.coef_var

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
        alpha: float = 0.5,
        drift: float = 0.2,
        activation_scale: float = 1.0,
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
        alpha : float
            Dirichlet concentration for cell-type activation sampling.
        drift : float
            Mixing weight between one-hot anchor and Dirichlet draw ``[0, 1]``.
        activation_scale : float
            Scalar multiplier on sampled activation vectors.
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
        return default_program_config(
            n_cells=n_cells,
            n_celltype=n_celltype,
            n_genes_per_program=n_genes_per_program,
            n_hk_genes=n_hk_genes,
            overlap=overlap,
            loading_range=loading_range,
            alpha=alpha,
            drift=drift,
            activation_scale=activation_scale,
            seed=seed,
        )

    # ------------------------------------------------------------------
    # Dict / YAML loaders
    #
    # Two construction styles are supported (mutually exclusive):
    #
    # 1. **Explicit** — the caller knows its program and cell-type names.
    #    Provide both ``programs`` (list of program dicts) and
    #    ``cell_type_specs`` (dict of celltype name → spec dict). Used by
    #    xeSim, where types come from the bundle annotation.
    #
    # 2. **Shorthand** — provide scalar ``n_celltype``, ``n_programs``,
    #    ``n_genes_per_program``, ``n_hk_genes``, ``overlap``,
    #    ``loading_range``, ``alpha``, ``drift``, ``activation_scale``,
    #    ``celltype_proportion``. Cell types auto-named ``ct_0, ct_1, …``;
    #    programs built via ``make_gene_programs`` + ``make_celltype_specs``.
    #    Used by the st-qc-simulation-benchmark for procedural sweeps.
    #
    # Dispatch: presence of either ``programs`` or ``cell_type_specs`` in
    # the dict switches to explicit; otherwise shorthand.
    # ------------------------------------------------------------------

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SimulationConfig":
        """Construct a SimulationConfig from a flat dict.

        See the class-level "Dict / YAML loaders" note above for the two
        styles. Keys other than the shorthand / explicit ones are passed
        straight to ``__init__`` (e.g. ``n_cells``, ``seed``, ``canvas_size``,
        ``continuity``, ``fuzziness``, ``leakage_by_celltype``,
        ``leakage_by_gene``, ``leak_dist_factor``, ``total_counts``,
        ``expression_baseline``, ``overdispersion_cv``,
        ``overdispersion_exponent``, ``overdispersion_jitter``,
        ``gene_names``).

        Parameters
        ----------
        d : dict
            Flat configuration dictionary (no nested ``simulation:`` block;
            use :meth:`from_yaml` for that).

        Returns
        -------
        SimulationConfig
        """
        d = dict(d)  # local copy; we mutate via .pop()

        # Convert optional gene_specs entries if present (works for either style).
        if "gene_specs" in d and d["gene_specs"] is not None:
            d["gene_specs"] = [_genespec_from_dict(g) for g in d["gene_specs"]]

        has_explicit = ("cell_type_specs" in d) or ("programs" in d)
        if has_explicit:
            # Explicit style: both keys must be present so the cell-type → program
            # references resolve cleanly. Helpful error rather than silent partial build.
            if "programs" not in d:
                raise ConfigValidationError(
                    "Explicit config style requires both 'programs' and "
                    "'cell_type_specs'; 'programs' is missing."
                )
            if "cell_type_specs" not in d:
                raise ConfigValidationError(
                    "Explicit config style requires both 'programs' and "
                    "'cell_type_specs'; 'cell_type_specs' is missing."
                )
            programs = [_program_from_dict(p) for p in d.pop("programs")]
            ct_specs_raw = d.pop("cell_type_specs")
            ct_specs = {
                name: _celltype_from_dict(name, spec)
                for name, spec in ct_specs_raw.items()
            }
            return cls(programs=programs, cell_type_specs=ct_specs, **d)

        # Shorthand style: peel the shorthand-only keys and build via the helpers.
        # Defaults match st-qc-simulation-benchmark/simulation/run_simulation.py.
        n_celltype = int(d.pop("n_celltype", 2))
        n_programs = int(d.pop("n_programs", n_celltype))
        n_genes_per_program = int(d.pop("n_genes_per_program", 50))
        n_hk_genes = int(d.pop("n_hk_genes", 50))
        overlap = float(d.pop("overlap", 0.0))
        loading_range = tuple(d.pop("loading_range", [5.0, 15.0]))
        alpha = float(d.pop("alpha", 0.5))
        drift = float(d.pop("drift", 0.2))
        activation_scale = float(d.pop("activation_scale", 1.0))
        celltype_proportion = d.pop("celltype_proportion", None)
        # Read 'seed' for helper RNG; do not pop — __init__ also needs it.
        seed = d.get("seed", 42)

        programs, gene_names = make_gene_programs(
            n_programs=n_programs,
            n_genes_per_program=n_genes_per_program,
            n_hk_genes=n_hk_genes,
            overlap=overlap,
            loading_range=loading_range,
            seed=seed,
        )
        cell_type_names = [f"ct_{i}" for i in range(n_celltype)]
        proportions = (
            celltype_proportion
            if celltype_proportion is not None
            else [1.0 / n_celltype] * n_celltype
        )
        ct_specs = make_celltype_specs(
            cell_types=cell_type_names,
            proportions=proportions,
            program_names=[p.name for p in programs],
            alpha=alpha,
            drift=drift,
            activation_scale=activation_scale,
            seed=seed,
        )
        return cls(
            programs=programs,
            gene_names=gene_names,
            cell_type_specs=ct_specs,
            **d,
        )

    @classmethod
    def from_yaml(cls, path: "str | Path") -> "SimulationConfig":
        """Load a SimulationConfig from a YAML file.

        Accepts either a flat document (top-level keys are configuration
        fields) or one wrapped in a top-level ``simulation:`` block — the
        latter matches the st-qc-simulation-benchmark schema so the same
        YAML can drive both standalone benchmark runs and embedded use.

        Requires PyYAML to be installed.
        """
        try:
            import yaml
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "SimulationConfig.from_yaml requires PyYAML. "
                "Install with `pip install pyyaml`."
            ) from e
        from pathlib import Path as _Path
        with open(_Path(path)) as f:
            doc = yaml.safe_load(f)
        # Allow either flat or {'simulation': {...}} wrapping. The latter
        # is the benchmark's schema; treat the inner block as the config.
        if isinstance(doc, dict) and "simulation" in doc and isinstance(doc["simulation"], dict):
            doc = doc["simulation"]
        return cls.from_dict(doc)


# ---------------------------------------------------------------------------
# Dict → dataclass helpers (used by SimulationConfig.from_dict)
# ---------------------------------------------------------------------------


def _program_from_dict(d: Dict[str, Any]) -> "ProgramSpec":
    """Build a ProgramSpec from a YAML/dict entry.

    Expected shape: ``{"name": str, "loading": dict[str|int, float],
    "description": str (optional)}``.
    """
    return ProgramSpec(
        name=d["name"],
        loading=d.get("loading", {}),
        description=d.get("description", ""),
    )


def _celltype_from_dict(name: str, d: Dict[str, Any]) -> "CellTypeSpec":
    """Build a CellTypeSpec from a YAML/dict entry keyed by cell-type name.

    Expected shape: ``{"n_cells": int|None, "proportion": float|None,
    "program_activations": dict[str, float], "program_variability": dict[str, float]}``.
    """
    return CellTypeSpec(
        name=name,
        n_cells=d.get("n_cells"),
        proportion=d.get("proportion"),
        program_activations=d.get("program_activations", {}),
        program_variability=d.get("program_variability", {}),
    )


def _genespec_from_dict(d: Dict[str, Any]) -> "GeneSpec":
    """Build a GeneSpec (per-gene mu/CV override) from a YAML/dict entry."""
    return GeneSpec(
        gene_identifier=d["gene_identifier"],
        mean_expression=float(d["mean_expression"]),
        coef_var=float(d["coef_var"]) if d.get("coef_var") is not None else None,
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
    program_names: Optional[List[str]] = None, # row names
    gene_names: Optional[List[str]] = None,    # col names
    total_genes: Optional[int] = None,
    overlap: float = 0.0,
    loading_range: Tuple[float, float] = (5.0, 15.0),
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

    # --- Matrix-first construction ---
    # Establish all marker gene names up front.
    total_marker_genes = sum(n_per_prog)
    gene_counter = 0
    gene_names_out: List[str] = []
    for _ in range(total_marker_genes):
        gene_names_out.append(gene_names[gene_counter] if gene_names is not None else f"gene_{gene_counter}")
        gene_counter += 1

    # Loading matrix M: shape (n_programs, total_marker_genes).
    # Block-diagonal primary assignment — vectorized via repeat indexing.
    M = np.zeros((n_programs, total_marker_genes), dtype=float)
    gene_prog_idx = np.repeat(np.arange(n_programs), n_per_prog)  # which program owns each gene
    M[gene_prog_idx, np.arange(total_marker_genes)] = rng.uniform(
        loading_range[0], loading_range[1], size=total_marker_genes
    )

    # Overlap: program i's genes get secondary loadings in program i+1 (non-cyclic).
    prog_boundaries = np.concatenate([[0], np.cumsum(n_per_prog)])
    if overlap > 0.0 and n_programs > 1:
        for i in range(n_programs - 1):
            s_i, e_i = int(prog_boundaries[i]), int(prog_boundaries[i + 1])
            n_in_block = e_i - s_i
            n_shared = max(0, round(n_in_block * overlap))
            if n_shared > 0:
                shared_cols = rng.choice(np.arange(s_i, e_i), size=n_shared, replace=False)
                M[i + 1, shared_cols] = rng.uniform(
                    loading_range[0], loading_range[1], size=n_shared
                )

    # Convert matrix rows → ProgramSpec list via class method
    programs: List[ProgramSpec] = ProgramSpec.from_loading_matrix(
        W=M,
        program_names=program_names,
        gene_names=gene_names_out,
        row_is_program=True,
        descriptions=[f"Gene expression program {pn}" for pn in program_names],
    )

    # Housekeeping genes: appended after marker genes, all loading on "Universal"
    if n_hk_genes > 0:
        hk_gene_names: List[str] = []
        for j in range(n_hk_genes):
            hk_gene_names.append(gene_names[gene_counter] if gene_names is not None else f"hk_{j}")
            gene_names_out.append(hk_gene_names[-1])
            gene_counter += 1
        programs.append(ProgramSpec(
            name="Universal",
            loading={gn: float(hk_loading) for gn in hk_gene_names},
            description="Shared housekeeping program",
        ))

    return programs, gene_names_out

# TODO: Similarly here, instead of creating individual celltype Specs, think about this as creating the activation and variation matrices first, 
# then convert it into a list of celltype_Specs. 
# Ask them to pass both activation and variation matrices, those matrices input should be added to the class methods in CellTypeSpec to allow them
# to use this as input to generate list of cell types
# I don't like this one-primary-program-per-cell-type kind of lazy initialization. Essentially this helper function is to create the two matrices
# We should have some parameters to easily define how many mainly activated program per cell type, 
# and how similar should each cell type be. This should be a parameter that once increases, cell types are more and more similar to each other, meaning that there are more overlap in their mainly activated cell types or their overlapping cell type activation are more similar to each other. 
# Can you find a parameter like that? 

def make_celltype_specs(
    cell_types: List[str],
    n_cells: Optional[Union[int, List[int]]] = None,
    proportions: Optional[Union[float, List[float]]] = None,
    program_names: Optional[List[str]] = None,
    # Option A: full activation matrix (n_celltypes × n_programs)
    activation_matrix: Optional[np.ndarray] = None,
    variability_fraction: float = 0.1,
    # Option B: anchor-plus-Dirichlet sampler
    alpha: float = 0.5,
    drift: float = 0.2,
    activation_scale: float = 1.0,
    suppression_threshold: float = 0.05,
    seed: Optional[int] = None,
) -> Dict[str, CellTypeSpec]:
    """Build a ``CellTypeSpec`` dict for multiple cell types.

    Two ways to specify how cell types activate gene programs:

    **Option A — activation matrix:**  Pass an explicit ``activation_matrix``
    of shape ``(n_celltypes, n_programs)``.  Row *i* gives the activation
    vector for cell type ``cell_types[i]``.

    **Option B — anchor-plus-Dirichlet sampler (default):**  For each cell
    type *i*, start from a one-hot anchor at program ``i % n_programs`` and
    mix in a Dirichlet draw:

    .. code-block:: text

        anchor_i = e_{i % n_programs}       # one-hot
        d_i ~ Dirichlet(alpha * ones(n_programs))
        a_i = (1 - drift) * anchor_i + drift * d_i
        a_i = activation_scale * a_i
        a_i[a_i < suppression_threshold] = 0

    ``drift=0`` reproduces the pure round-robin baseline; ``drift=1`` is a
    pure Dirichlet draw with no guaranteed dominant program.

    Parameters
    ----------
    cell_types : list of str
        Names of all cell types to configure.
    n_cells : int or list of int, optional
        Absolute cell counts.  Single int = same count for all cell types;
        list = per-type counts.  Mutually exclusive with ``proportions``.
    proportions : float or list of float, optional
        Fractional proportions normalised to sum to 1.  Mutually exclusive
        with ``n_cells``.
    program_names : list of str, optional
        Ordered program names.  Required for Option B.
    activation_matrix : ndarray of shape (n_celltypes, n_programs), optional
        Option A: explicit per-cell-type activation vectors.
    variability_fraction : float
        Per-cell activation variability SD = ``variability_fraction × activation``
        for each active program.  Applied in both options.
    alpha : float
        Dirichlet concentration for Option B perturbation.  Small (e.g. 0.1)
        → spiked; large (e.g. 5.0) → diffuse.
    drift : float
        Mixing weight between anchor and Dirichlet draw ``[0, 1]``.
        ``0.0`` = pure one-hot anchor; ``1.0`` = pure Dirichlet.
    activation_scale : float
        Scalar multiplier on the final activation vector.
    suppression_threshold : float
        Zero out activations below this value after scaling.
    seed : int, optional
        Random seed for Option B sampling.

    Returns
    -------
    dict of str → CellTypeSpec

    Examples
    --------
    Anchor-plus-Dirichlet with moderate drift:

    >>> programs, gene_names = make_gene_programs(n_programs=3, n_genes_per_program=20)
    >>> ct_specs = make_celltype_specs(
    ...     cell_types=["ct_0", "ct_1", "ct_2"],
    ...     proportions=[1/3, 1/3, 1/3],
    ...     program_names=[p.name for p in programs],
    ...     alpha=0.5, drift=0.2,
    ... )

    Explicit activation matrix (Option A):

    >>> A = np.array([[1.0, 0.05], [0.05, 1.0]])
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
    if not 0.0 <= drift <= 1.0:
        raise ValueError(f"drift must be in [0, 1], got {drift}")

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
        # Option A: use provided matrix directly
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
        # Option B: anchor-plus-Dirichlet sampler
        if program_names is None:
            raise ValueError(
                "program_names is required when activation_matrix is not provided."
            )
        prog_names_used = program_names
        n_prog = len(program_names)
        rng_b = np.random.default_rng(seed)

        # One-hot anchor matrix: (n_ct, n_prog) — row i has 1 at i % n_prog
        anchor = np.zeros((n_ct, n_prog), dtype=float)
        anchor[np.arange(n_ct), np.arange(n_ct) % n_prog] = 1.0

        # Dirichlet draws: (n_ct, n_prog)
        dirichlet_draws = rng_b.dirichlet(alpha * np.ones(n_prog), size=n_ct)

        # Mix anchor and Dirichlet, then scale and suppress
        act_arr = ((1.0 - drift) * anchor + drift * dirichlet_draws) * activation_scale
        act_arr[act_arr < suppression_threshold] = 0.0

    # Delegate to CellTypeSpec class method for the final construction
    return CellTypeSpec.from_activation_matrix(
        A=act_arr,
        celltype_names=cell_types,
        program_names=prog_names_used,
        variability_fraction=variability_fraction,
        n_cells=ct_n_cells if any(v is not None for v in ct_n_cells) else None,
        proportions=ct_proportions if any(v is not None for v in ct_proportions) else None,
    )

def default_program_config(
    n_cells: int = 200,
    n_celltype: int = 3,
    n_genes_per_program: int = 20,
    n_hk_genes: int = 50,
    overlap: float = 0.0,
    loading_range: Tuple[float, float] = (5.0, 15.0),
    alpha: float = 0.5,
    drift: float = 0.2,
    activation_scale: float = 1.0,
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
    alpha : float
        Dirichlet concentration for cell-type activation sampling.
        Small → spiked (exclusive); large → diffuse (mixed).
    drift : float
        Mixing weight between the one-hot anchor and the Dirichlet draw
        ``[0, 1]``.  ``0.0`` = pure round-robin; ``1.0`` = pure Dirichlet.
    activation_scale : float
        Scalar multiplier on sampled activation vectors.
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
        alpha=alpha,
        drift=drift,
        activation_scale=activation_scale,
        seed=seed,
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
