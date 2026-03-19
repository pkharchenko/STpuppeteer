import numpy as np

def generate_spec_points(
    instance: PrototypeSpecInstance,
) -> np.ndarray:
    """Generate centroid positions for one spec instance."""
    
    # 1. Scale pattern params
    scaled_params = ...  # scale all float values in instance.spec.pattern_params
    
    # 2. Dispatch to correct place_* function
    if instance.spec.pattern == "cluster":
        points = place_cluster(center=instance.center, ...)
    elif instance.spec.pattern == "ring":
        points = place_ring(center=instance.center, ...)
    elif instance.spec.pattern == "chain":
        points = place_chain(center=instance.center, ...)
    
    return points

def get_exclusion_zones(
    nuc_polygons: List[Polygon],
    buffer: float = 5.0
) -> shapely.Polygon:
    """
    Compute union of nucleus polygons as exclusion zone for background.
    """

def generate_prototype_nuclei(
    instance: PrototypeSpecInstance,
    positions: np.ndarray,
    cell_type_labels: np.ndarray,
) -> List[Polygon]:
    """
    Generate nucleus polygons for prototype cells using instance morphology.
    """

def insert_prototypes(
    instances: List[PrototypeSpecInstance],
    n_background: int,
    canvas_size: float,
    max_area: float,
    seed: int = 42,
) -> CellLayout:
    """
    Full composition: place prototypes + sample background + return CellLayout.
    """


    