"""
Prototype generation and insertion for STpuppeteer.

This module handles:
- Generating cell positions from PrototypeSpecInstances
- Computing exclusion zones from prototype nuclei
- Composing prototype cells with background cells into a CellLayout
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import shapely
from shapely.ops import unary_union
from shapely.geometry import Polygon

from .spatial_patterns import (
    place_cluster,
    place_ring,
    place_chain,
    compute_orientations,
    sample_outside,
    get_background_point_pattern,
)
from .morphology import generate_nuc_polygons, generate_nuclei_by_celltype
from .cells import generate_celltypes
from .utils import _scaled_n_cells


# ─────────────────────────────────────────────────────────────
# CellLayout — output container for composed scene
# ─────────────────────────────────────────────────────────────

@dataclass
class CellLayout:
    """
    Container for all cell positions and metadata after composition.

    Attributes
    ----------
    positions : np.ndarray, shape (n_cells, 2)
        Centroid positions of all cells.
    cell_type : np.ndarray, shape (n_cells,)
        Cell type label per cell (string).
    prototype_id : np.ndarray, shape (n_cells,)
        Prototype ID per cell. 0 = background.
    nuc_polygons : list of Polygon
        Nucleus polygon per cell, same order as positions.
    """
    positions: np.ndarray
    cell_type: np.ndarray
    prototype_id: np.ndarray
    nuc_polygons: List[Polygon]

# ─────────────────────────────────────────────────────────────
# Core prototype functions
# ─────────────────────────────────────────────────────────────

def _scale_pattern_params(pattern_params: dict, scale: float) -> dict:
    """Scale all float values in pattern_params by scale factor."""
    return {
        k: v * scale if isinstance(v, (int, float)) and not isinstance(v, bool) else v
        for k, v in pattern_params.items()
    }


def generate_spec_points(
    instance,  # PrototypeSpecInstance
) -> np.ndarray:
    """
    Generate centroid positions for one PrototypeSpecInstance.

    Parameters
    ----------
    instance : PrototypeSpecInstance
        Spec instance with center, scale, orientation_offset.

    Returns
    -------
    np.ndarray, shape (n_cells, 2)
        Cell centroid positions.
    """
    spec = instance.spec
    scaled_params = _scale_pattern_params(spec.pattern_params, instance.scale)
    n_cells = _scaled_n_cells(spec.n_cells, instance.scale, spec.pattern)

    # Combine pattern orientation with instance offset
    base_orientation = scaled_params.pop("orientation", 0.0)
    orientation = base_orientation + instance.orientation_offset

    if spec.pattern == "cluster":
        points = place_cluster(
            center=instance.center,
            n_points=n_cells,
            orientation=orientation,
            seed=instance.seed,
            **scaled_params,
        )
    elif spec.pattern == "ring":
        points = place_ring(
            center=instance.center,
            n_points=n_cells,
            orientation=orientation,
            seed=instance.seed,
            **scaled_params,
        )
    elif spec.pattern == "chain":
        points = place_chain(
            center=instance.center,
            n_points=n_cells,
            orientation=orientation,
            seed=instance.seed,
            **scaled_params,
        )
    else:
        raise ValueError(f"Unknown pattern: {spec.pattern}")

    return points


def generate_spec_cell_types(
    instance,  # PrototypeSpecInstance
    n_points: int,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Sample cell type labels for a spec instance according to composition.

    Parameters
    ----------
    instance : PrototypeSpecInstance
        Spec instance containing cell_type_composition.
    n_points : int
        Number of cells to label.
    seed : int, optional
        Random seed.

    Returns
    -------
    np.ndarray of str, shape (n_points,)
        Cell type label per cell.
    """
    rng = np.random.default_rng(seed)
    composition = instance.spec.cell_type_composition
    cell_types = list(composition.keys())
    probs = np.array(list(composition.values()), dtype=float)
    probs /= probs.sum()  # normalize to be safe
    return rng.choice(cell_types, size=n_points, p=probs)


def generate_spec_nuclei(
    instance,  # PrototypeSpecInstance
    positions: np.ndarray,
    seed: Optional[int] = None,
) -> List[Polygon]:
    """
    Generate nucleus polygons for a spec instance using its MorphologySpec.

    Orientation per cell is computed based on orientation_mode
    (radial, tangential, aligned, or random).

    Parameters
    ----------
    instance : PrototypeSpecInstance
        Spec instance with morphology and center.
    positions : np.ndarray, shape (n, 2)
        Cell centroid positions.
    seed : int, optional
        Random seed.

    Returns
    -------
    list of Polygon
        Nucleus polygon per cell.
    """
    morph = instance.spec.morphology.resolve()
    mode = morph.orientation_mode

    orientations = compute_orientations(
        points=positions,
        mode=mode,
        center=instance.center,
        axis_angle=(
            instance.orientation_offset
            if morph.orientation_axis is None
            else morph.orientation_axis + instance.orientation_offset
        ),
        orientation_noise=morph.orientation_noise,
        seed=seed,
    )

    return generate_nuc_polygons(
        cell_centroids=positions,
        mean_area=morph.mean_area,
        cv_area=morph.cv_area,
        n_vertices=morph.n_vertices,
        boundary_noise_apt=morph.boundary_noise_apt,
        elongation=morph.elongation,
        orientations=orientations,
        seed=seed,
    )


def get_exclusion_zones(
    nuc_polygons: List[Polygon],
    buffer: float = 5.0,
) -> shapely.Polygon:
    """
    Compute union of buffered nucleus polygons as exclusion zone.

    Parameters
    ----------
    nuc_polygons : list of Polygon
        Prototype nucleus polygons.
    buffer : float
        Extra buffer around each nucleus in canvas units.

    Returns
    -------
    shapely.Polygon
        Union of all buffered nuclei — background will be sampled outside this.
    """
    buffered = [p.buffer(buffer) for p in nuc_polygons]
    return unary_union(buffered)


# ─────────────────────────────────────────────────────────────
# Top-level composition
# ─────────────────────────────────────────────────────────────

def insert_prototypes(
    instances: list,  # List[PrototypeSpecInstance | PrototypeSceneInstance]
    n_background: int,
    canvas_size: float,
    ct_prop: dict,
    max_area: float,
    celltype_morphology: Optional[dict] = None,
    default_morphology=None,
    continuity: float = 0.3,
    fuzziness: float = 0.0,
    d_cell_buffer: float = 5.0,
    seed: int = 42,
) -> CellLayout:
    """
    Full composition: generate prototype cells, sample background, assign
    background cell types spatially, then generate nuclei per cell type.

    Parameters
    ----------
    instances : list of PrototypeSpecInstance or PrototypeSceneInstance
        All prototype instances to insert. SceneInstances are automatically
        decomposed into SpecInstances via to_spec_instances().
    n_background : int
        Number of background cells to generate.
    canvas_size : float
        Side length of square canvas in µm.
    ct_prop : dict
        Cell type definition passed to generate_celltypes for background cells.
    max_area : float
        Maximum nucleus area (used for Poisson disk spacing).
    celltype_morphology : dict, optional
        Maps celltype name → MorphologySpec for per-type nucleus generation.
        Falls back to default MorphologySpec for missing cell types.
    continuity : float
        Proportion of total cells each territory seed claims; in (0, 1].
        Higher = larger blobs. n_seeds ∝ prop_k / continuity².
    fuzziness : float
        Boundary blur for background cell type assignment; [0, 1).
    d_cell_buffer : float
        Buffer around prototype nuclei for exclusion zone.
    seed : int
        Random seed.

    Returns
    -------
    CellLayout
        All cell positions, types, prototype IDs, and nucleus polygons.
    """
    # Flatten SceneInstances into SpecInstances
    spec_instances = []
    for inst in instances:
        if hasattr(inst, "to_spec_instances"):
            spec_instances.extend(inst.to_spec_instances())
        else:
            spec_instances.append(inst)

    # ── 1. Generate prototype points, cell types, nuclei ──────────────────
    all_proto_positions = []
    all_proto_cell_types = []
    all_proto_ids = []
    all_proto_nuclei = []

    for inst in spec_instances:
        if inst.seed is None:
            inst.seed = seed
        if inst.spec.cell_type_composition is None:
            inst.spec.cell_type_composition = ct_prop

        positions = generate_spec_points(inst)
        cell_types = generate_spec_cell_types(inst, len(positions), seed=inst.seed)
        nuclei = generate_spec_nuclei(inst, positions, seed=inst.seed)

        all_proto_positions.append(positions)
        all_proto_cell_types.append(cell_types)
        all_proto_ids.append(np.full(len(positions), inst.prototype_id))
        all_proto_nuclei.extend(nuclei)

    proto_positions = np.vstack(all_proto_positions)
    proto_cell_types = np.concatenate(all_proto_cell_types)
    proto_ids = np.concatenate(all_proto_ids)

    # ── 2. Compute exclusion zone from prototype nuclei ───────────────────
    exclusion_zone = get_exclusion_zones(all_proto_nuclei, buffer=d_cell_buffer)

    # ── 3. Sample background avoiding prototype regions ───────────────────
    bg_positions = sample_outside(
        n_points=n_background,
        exclusion_areas=[exclusion_zone],
        canvas_size=canvas_size,
        max_area=max_area,
        seed=seed,
    )

    # ── 4. Assign background cell types spatially ─────────────────────────
    bg_cell_types = generate_celltypes(
        n_cells=len(bg_positions),
        ct_prop=ct_prop,
        positions=bg_positions,
        continuity=continuity,
        fuzziness=fuzziness,
        seed=seed,
    )

    # ── 5. Generate background nuclei per cell type ───────────────────────
    bg_nuclei = generate_nuclei_by_celltype(
        positions=bg_positions,
        cell_types=bg_cell_types,
        celltype_morphology=celltype_morphology,
        default_morphology=default_morphology,
        seed=seed,
    )
    bg_ids = np.zeros(len(bg_positions), dtype=int)

    # ── 5. Concatenate all ────────────────────────────────────────────────
    all_positions = np.vstack([proto_positions, bg_positions])
    all_cell_types = np.concatenate([proto_cell_types, bg_cell_types])
    all_ids = np.concatenate([proto_ids, bg_ids])
    all_nuclei = all_proto_nuclei + bg_nuclei

    return CellLayout(
        positions=all_positions,
        cell_type=all_cell_types,
        prototype_id=all_ids,
        nuc_polygons=all_nuclei,
    )