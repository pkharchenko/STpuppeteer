"""
Configuration management for STpuppeteer simulations.

This module provides a clean, validated configuration system using dataclasses
with sensible defaults and automatic validation.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict, Union, List, Optional, Any
import warnings
import numpy as np


def _validate_positive(value: Union[int, float], name: str) -> None:
    """Validate that a value is positive."""
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def _validate_probability(value: float, name: str) -> None:
    """Validate that a value is a valid probability [0, 1]."""
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1], got {value}")


def _normalize_celltype_dict(
    values: Union[int, float, List, Dict[str, Any]], 
    n_celltype: int,
    param_name: str
) -> Dict[str, Any]:
    """
    Convert various input formats to a celltype dictionary.
    
    Parameters
    ----------
    values : int, float, list, or dict
        Value(s) to convert. Can be:
        - Single value (int/float): applied to all celltypes
        - List: must match n_celltype in length
        - Dict: used as-is (keys should match celltype naming)
    n_celltype : int
        Number of celltypes
    param_name : str
        Parameter name for error messages
        
    Returns
    -------
    dict
        Dictionary mapping celltype names to values
    """
    n_celltype = int(n_celltype)
    
    if isinstance(values, (int, float)):
        return {f"ct_{i}": values for i in range(n_celltype)}
    
    elif isinstance(values, list):
        if len(values) != n_celltype:
            if len(values) > 0 and n_celltype % len(values) == 0:
                # Repeat pattern to match n_celltype
                repeats = n_celltype // len(values)
                values = values * repeats
            else:
                raise ValueError(
                    f"{param_name}: list length ({len(values)}) must match "
                    f"n_celltype ({n_celltype}) or be a divisor of it"
                )
        return {f"ct_{i}": val for i, val in enumerate(values)}
    
    elif isinstance(values, dict):
        return values
    
    else:
        raise TypeError(
            f"{param_name} must be int, float, list, or dict, got {type(values).__name__}"
        )

_MORPHOLOGY_HARDCODED_DEFAULTS: Dict[str, Any] = {
    "mean_area": 24.0,
    "cv_area": 0.5,
    "elongation": 1.2,
    "boundary_noise_apt": 0.1,
    "n_vertices": 12,
    "orientation_mode": "random",
    "orientation_noise": 0.1,
    "orientation_axis": None,   # None is a valid "no-axis" value for non-aligned modes
    "expansion_ratio": 1.8,
}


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

    # ------------------------------------------------------------------
    @classmethod
    def default(cls) -> "MorphologySpec":
        """Return a fully-populated spec with the standard hard-coded values."""
        return cls(**_MORPHOLOGY_HARDCODED_DEFAULTS)

    def resolve(self, default: Optional["MorphologySpec"] = None) -> "MorphologySpec":
        """
        Return a fully-populated ``MorphologySpec``.

        ``None`` fields are filled first from *default* (if provided),
        then from :data:`_MORPHOLOGY_HARDCODED_DEFAULTS`.  ``orientation_axis``
        is special: ``None`` is a valid "no axis" value, so it is only
        replaced by *default*'s value when that value is not ``None``
        itself — matching the same rule as every other field.

        Parameters
        ----------
        default : MorphologySpec, optional
            Base spec to inherit ``None`` fields from.

        Returns
        -------
        MorphologySpec
            A new instance with no ``None`` fields (except possibly
            ``orientation_axis``, which legitimately stays ``None`` when
            neither *self* nor *default* nor the hard-coded defaults
            supply a value).
        """
        from dataclasses import fields as _fields
        kwargs: Dict[str, Any] = {}
        for f in _fields(self):
            val = getattr(self, f.name)
            if val is None:
                # Try the provided default
                if default is not None:
                    fallback = getattr(default, f.name)
                    if fallback is not None:
                        val = fallback
                # Fall back to hard-coded defaults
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
    
    This class provides a centralized, validated configuration system for all
    simulation parameters. Parameters are organized into logical groups:
    - Cell/tissue structure
    - Gene expression
    - Transcript distribution
    - Technical parameters
    
    All parameters can be provided as:
    - Single values (applied to all celltypes)
    - Lists (one per celltype)
    - Dicts (explicit celltype mapping)
    
    Attributes
    ----------
    seed : int
        Random seed for reproducibility
    
    # Cell/Tissue Parameters
    n_cells : int
        Number of cells to simulate
    n_celltype : int
        Number of distinct cell types
    celltype_proportion : Union[Dict, List, float]
        Cell type proportions or counts. If dict, keys are celltype names.
        If list/float summing to 1.0, interpreted as proportions.
        If summing to n_cells, interpreted as counts.
    continuity: float
        How much proportion should each blob on space take, proportion = continuity ** 2
    fuzziness: float, 0-1
        How "smooth" the cell type boudnaries are, 0 - smooth, 1 - completely random
    
    # Gene Expression Parameters
    n_genes : int
        Total number of genes to simulate
    n_markers : Union[Dict, List, int]
        Number of marker genes per celltype
    ### A bit of intuition for those parameters ###
    marker_mu: How much marker genes should express themselves on average
    marker_cv: How consistent is mean expression **across genes**
    theta_alpha/rate: How consisten is per gene expression **across cell** (alpha / rate = mean theta)
    ### ======================================= ### 
    marker_mu : float
        Mean expression for marker genes
    marker_cv : float
        Coefficient of variation for marker genes
    hk_mu : float
        Mean expression for housekeeping genes (intermediate, consistent across celltypes)
    hk_cv : float
        Coefficient of variation for housekeeping genes (low, e.g. 0.3)
    silence_mu : float
        Mean expression for silent genes
    silence_cv : float
        Coefficient of variation for silent genes
    theta_alpha : float
        Shape parameter for NB dispersion prior
    theta_rate : float
        Rate parameter for NB dispersion prior
    
    # Transcript Parameters
    leakage_by_celltype : Union[Dict, List, float]
        Probability of transcript leakage per celltype
    leak_dist_factor : float
        Multiplier for maximum leakage distance (relative to cell radius)
    total_transcript_counts: int
        (Optional) the total amount of transcripts sampled
    
    # Internal (auto-computed)
    _celltype_names : List[str]
        Cached celltype names after normalization
    """
    
    # ========== Random Seed ==========
    seed: int = 42
    canvas_size: float = 200.0
    
    # ========== Cell/Tissue Structure ==========
    n_cells: int = 100
    n_celltype: int = 3
    celltype_proportion: Union[Dict[str, float], List[float], float] = field(
        default_factory=lambda: [0.4, 0.3, 0.3]
    )
    continuity: float = 0.2    # avg proportion of cells per territory seed; higher = larger spatial blobs
    fuzziness: float = 0.05       # boundary blur between cell type regions; [0, 1)
    celltype_morphology: Dict[str, MorphologySpec] = field(default_factory=dict)
    default_morphology: "MorphologySpec" = field(default_factory=MorphologySpec.default)
    
    # ========== Gene Expression ==========
    n_genes: int = 300
    n_markers: Union[Dict[str, int], List[int], int] = 50
    marker_mu: float = 0.75
    marker_cv: float = 0.6
    hk_mu: float = 0.2
    hk_cv: float = 0.3
    silence_mu: float = 0.05
    silence_cv: float = 1.0
    theta_alpha: float = 2.0
    theta_rate: float = 1.0
    
    # ========== Transcript Behavior ==========
    leakage_by_celltype: Union[Dict[str, float], List[float], float] = 0.1
    leakage_by_gene: Optional[Union[Dict[str, float], List[float], float]] = None
    leak_dist_factor: float = 1.0
    total_counts: Optional[int] = None
    
    # ========== Internal ==========
    _celltype_names: List[str] = field(default_factory=list, init=False, repr=False)
    
    def __post_init__(self):
        """Validate and normalize all parameters after initialization."""
        self._validate_basic_params()
        self._normalize_celltype_params()
        self._validate_gene_params()
    
    def _validate_basic_params(self) -> None:
        """Validate basic numeric parameters."""
        _validate_positive(self.n_cells, "n_cells")
        _validate_positive(self.n_celltype, "n_celltype")
        _validate_positive(self.n_genes, "n_genes")
        _validate_positive(self.marker_cv, "marker_cv")
        _validate_positive(self.marker_mu, "marker_mu")
        _validate_positive(self.silence_mu, "silence_mu")
        _validate_positive(self.silence_cv, "silence_cv")
        _validate_positive(self.theta_alpha, "theta_alpha")
        _validate_positive(self.theta_rate, "theta_rate")
        _validate_positive(self.leak_dist_factor, "leak_dist_factor")
        if not 0 < self.continuity <= 1:
            raise ValueError(f"Continuity must be in (0, 1], got {self.continuity}")
        if not 0 <= self.fuzziness < 1:
            raise ValueError(f"fuzziness must be in [0, 1), got {self.fuzziness}")
    
    def _normalize_celltype_params(self) -> None:
        """Normalize celltype-specific parameters to dict format."""
        self.n_markers = _normalize_celltype_dict(
            self.n_markers, self.n_celltype, "n_markers"
        )
        self.celltype_proportion = _normalize_celltype_dict(
            self.celltype_proportion, self.n_celltype, "celltype_proportion"
        )
        self.leakage_by_celltype = _normalize_celltype_dict(
            self.leakage_by_celltype, self.n_celltype, "leakage_by_celltype"
        )
        
        # Cache celltype names
        self._celltype_names = list(self.celltype_proportion.keys())
        
        # Validate leakage probabilities
        for ct, prob in self.leakage_by_celltype.items():
            _validate_probability(prob, f"leakage_by_celltype[{ct}]")
    
    def _validate_gene_params(self) -> None:
        """Validate gene-related parameters."""
        total_markers = sum(self.n_markers.values())
        if total_markers > self.n_genes:
            raise ValueError(
                f"Total marker genes ({total_markers}) exceeds "
                f"n_genes ({self.n_genes})"
            )
        
        # Warn if housekeeping genes would be very few
        n_housekeeping = self.n_genes - total_markers
        if n_housekeeping < 10:
            warnings.warn(
                f"Only {n_housekeeping} housekeeping genes will be simulated. "
                f"Consider increasing n_genes or decreasing n_markers."
            )

        raw = self.leakage_by_gene
        if raw is not None:
            if isinstance(raw, (int, float)):
                _validate_probability(float(raw), "leakage_by_gene")
            elif isinstance(raw, list):
                if len(raw) != self.n_genes:
                    raise ValueError(
                        f"leakage_by_gene list length ({len(raw)}) != n_genes ({self.n_genes})"
                    )
                for i, v in enumerate(raw):
                    _validate_probability(float(v), f"leakage_by_gene[{i}]")
            elif isinstance(raw, dict):
                if not raw:
                    pass  # empty dict is fine
                else:
                    first_key = next(iter(raw))
                    if isinstance(first_key, int):
                        for idx, v in raw.items():
                            if idx < 0 or idx >= self.n_genes:
                                raise ValueError(
                                    f"leakage_by_gene index {idx} out of range [0, {self.n_genes})"
                                )
                            _validate_probability(float(v), f"leakage_by_gene[{idx}]")
                    else:
                        for k, v in raw.items():
                            _validate_probability(float(v), f"leakage_by_gene[{k!r}]")
            else:
                raise TypeError("leakage_by_gene must be None, float, list, or dict")


    def validate_celltype_proportion(self) -> None:
        """
        Validate and normalize celltype_proportion to ensure it's consistent with n_cells.
        
        Converts proportions to counts or validates counts sum to n_cells.
        """
        values = list(self.celltype_proportion.values())
        total = sum(values)
        
        # Check if proportions (sum to 1.0) or counts (sum to n_cells)
        if abs(total - 1.0) < 1e-6:
            # Proportions: leave as-is, will be converted during cell generation
            pass
        elif abs(total - self.n_cells) < 1e-6:
            # Counts: validate all are integers
            if not all(isinstance(v, int) or v.is_integer() for v in values):
                raise ValueError("celltype_proportion counts must be integers")
        else:
            raise ValueError(
                f"celltype_proportion values must sum to 1.0 (proportions) or "
                f"n_cells ({self.n_cells}), got {total}"
            )
    
    @property
    def celltype_names(self) -> List[str]:
        """Get list of celltype names."""
        return self._celltype_names
    
    @property
    def n_housekeeping_genes(self) -> int:
        """Get number of housekeeping genes."""
        return self.n_genes - sum(self.n_markers.values())
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary, excluding internal fields."""
        return {
            k: v for k, v in asdict(self).items() 
            if not k.startswith('_')
        }
    
    def summary(self) -> str:
        """Generate a human-readable summary of the configuration."""
        lines = [
            "=" * 60,
            "STpuppeteer Simulation Configuration",
            "=" * 60,
            f"Random Seed: {self.seed}",
            "",
            "Cell/Tissue Structure:",
            f"  Cells: {self.n_cells}",
            f"  Cell types: {self.n_celltype}",
            f"  Cell type distribution: {self.celltype_proportion}",
            f"  Spatial continuity: {self.continuity}",
            f"  Boundary fuzziness: {self.fuzziness}",
            f"  Default morphology: {self.default_morphology}",
            "",
            "Gene Expression:",
            f"  Total genes: {self.n_genes}",
            f"  Marker genes per type: {self.n_markers}",
            f"  Housekeeping genes: {self.n_housekeeping_genes}",
            f"  Marker expression: µ={self.marker_mu}, CV={self.marker_cv}",
            f"  Silence expression: µ={self.silence_mu}, CV={self.silence_cv}",
            f"  Theta prior: α={self.theta_alpha}, rate={self.theta_rate}",
            "",
            "Transcript Behavior:",
            f"  Leakage by celltype: {self.leakage_by_celltype}",
            f"  Leakage distance factor: {self.leak_dist_factor}",
            "=" * 60,
        ]
        return "\n".join(lines)
    
    def __repr__(self) -> str:
        """Concise representation showing key parameters."""
        return (
            f"SimulationConfig(n_cells={self.n_cells}, "
            f"n_celltype={self.n_celltype}, n_genes={self.n_genes}, "
            f"seed={self.seed})"
        )


@dataclass  
class PrototypeSpec:
    """
    Template for one spatial pattern within a prototype scene.
    No position — that is assigned at instantiation time.
    """
    pattern: str                            # "cluster", "ring", "chain"
    pattern_params: Dict[str, Any] = field(default_factory=dict)         # pattern-specific params e.g. radius, inner_radius
    cell_type_composition: Optional[Dict[str, float]] = None # e.g. {"tumor": 0.7, "Tcell": 0.3}
    morphology: MorphologySpec = field(default_factory=MorphologySpec.default)
    n_cells: int = 30                       # cells to place for this spec
    spatial_bias: Optional[Dict[str, Dict]] = None  # e.g. {"tumor": {"offset": (-0.5, 0)}}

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

    # Sampling distributions for instantiation
    scale_range: tuple = (0.5, 1.5)        # uniform scale factor range
    orientation_range: tuple = (0, 2 * np.pi)  # uniform orientation range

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
    prototype_id: int = 1        # for ground truth labeling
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

# Backward compatibility alias
SpotlessConfig = SimulationConfig
