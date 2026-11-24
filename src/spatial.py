"""Bounded static Voronoi cells: nearest observed player, not interception probabilities."""
import numpy as np


def polygon_area(polygon):
    points = np.asarray(polygon, dtype=float)
    if len(points) < 3:
        return 0.0
    return float(abs(np.dot(points[:, 0], np.roll(points[:, 1], -1)) - np.dot(points[:, 1], np.roll(points[:, 0], -1))) / 2)


def clip_half_plane(polygon, normal, bound, tolerance=1e-9):
    if not polygon:
        return []
    result = []
    previous = np.asarray(polygon[-1])
    previous_inside = float(normal @ previous) <= bound + tolerance
    for point in polygon:
        current = np.asarray(point)
        current_inside = float(normal @ current) <= bound + tolerance
        if current_inside != previous_inside:
            direction = current - previous
            denominator = float(normal @ direction)
            if abs(denominator) > 1e-14:
                fraction = np.clip((bound - float(normal @ previous)) / denominator, 0, 1)
                result.append((previous + fraction * direction).tolist())
        if current_inside:
            result.append(current.tolist())
        previous, previous_inside = current, current_inside
    return result


def bounded_voronoi(positions, length=120.0, width=80.0):
    """Clip each player's cell to the pitch by pairwise bisector half-planes.

    Duplicate sites are deterministically assigned to the first observed player.
    This is a geometric snapshot in the supplied coordinate units, with no speed model.
    """
    points = np.asarray(positions, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all() or not len(points):
        raise ValueError("Finite player coordinates with shape (n,2) are required.")
    if length <= 0 or width <= 0:
        raise ValueError("Pitch dimensions must be positive.")
    cells = []
    for i, player in enumerate(points):
        polygon = [[0., 0.], [length, 0.], [length, width], [0., width]]
        for j, other in enumerate(points):
            if i == j:
                continue
            if np.linalg.norm(player - other) < 1e-9:
                if j < i:
                    polygon = []
                    break
                continue
            normal = 2 * (other - player)
            bound = float(other @ other - player @ player)
            polygon = clip_half_plane(polygon, normal, bound)
            if not polygon:
                break
        cells.append({"polygon": polygon, "area": polygon_area(polygon)})
    if not np.isclose(sum(cell["area"] for cell in cells), length * width, rtol=1e-7, atol=1e-6):
        raise ValueError("Voronoi cells do not partition the pitch.")
    return cells
