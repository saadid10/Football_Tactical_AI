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


# Physical conversion factors: StatsBomb [0..120]x[0..80] -> UEFA standard [0..105m]x[0..68m]
SB_TO_METERS_X = 105.0 / 120.0
SB_TO_METERS_Y = 68.0 / 80.0


def dynamic_pitch_control(
    home_xy: np.ndarray,
    home_vel_sb: np.ndarray | None,
    away_xy: np.ndarray,
    away_vel_sb: np.ndarray | None,
    nx: int = 60,
    ny: int = 40,
    reaction_time: float = 0.55,
    vmax_mps: float = 10.2,
    sigma_t: float = 0.45,
    coop_temp: float = 0.25,
) -> dict:
    """Physics-based continuous Pitch Control (Spearman / Fernandez-Bornn arrival-time surface).

    Accounts for each player's instantaneous velocity vector during `reaction_time` (inertia),
    isotropic sprint speed `vmax_mps` in physical UEFA meters (105m x 68m), cooperative
    teammate arrival reinforcement (`coop_temp`), and logistic interception uncertainty `sigma_t`.
    """
    h_pts = np.asarray(home_xy, dtype=float)
    a_pts = np.asarray(away_xy, dtype=float)
    if h_pts.ndim != 2 or h_pts.shape[1] != 2 or a_pts.ndim != 2 or a_pts.shape[1] != 2:
        raise ValueError("home_xy and away_xy must have shape (n, 2).")
    if len(h_pts) == 0 or len(a_pts) == 0:
        raise ValueError("Both teams must have at least one active player on pitch.")

    h_v = np.zeros_like(h_pts) if home_vel_sb is None else np.asarray(home_vel_sb, dtype=float)
    a_v = np.zeros_like(a_pts) if away_vel_sb is None else np.asarray(away_vel_sb, dtype=float)
    h_v = np.nan_to_num(h_v, nan=0.0)
    a_v = np.nan_to_num(a_v, nan=0.0)

    scale = np.array([SB_TO_METERS_X, SB_TO_METERS_Y], dtype=float)
    h_pos_m = h_pts * scale
    a_pos_m = a_pts * scale
    h_vel_m = h_v * scale
    a_vel_m = a_v * scale

    # Clamp speeds to physiological sprint ceiling (10.8 m/s ~ 38.9 km/h)
    for vel_m in (h_vel_m, a_vel_m):
        speeds = np.linalg.norm(vel_m, axis=1, keepdims=True)
        too_fast = speeds > 10.8
        if np.any(too_fast):
            vel_m[:] = np.where(too_fast, vel_m * (10.8 / np.maximum(speeds, 1e-6)), vel_m)

    # Inertial target positions after reaction_time
    h_proj_m = h_pos_m + h_vel_m * reaction_time
    a_proj_m = a_pos_m + a_vel_m * reaction_time

    x_edges = np.linspace(0.0, 120.0, nx + 1)
    y_edges = np.linspace(0.0, 80.0, ny + 1)
    xc_m = 0.5 * (x_edges[:-1] + x_edges[1:]) * SB_TO_METERS_X
    yc_m = 0.5 * (y_edges[:-1] + y_edges[1:]) * SB_TO_METERS_Y
    gx_m, gy_m = np.meshgrid(xc_m, yc_m)  # shape (ny, nx)
    grid_m = np.stack([gx_m, gy_m], axis=-1)  # (ny, nx, 2)

    def _effective_arrival(proj_m: np.ndarray) -> np.ndarray:
        # dists: (ny, nx, n_players)
        diff = grid_m[:, :, None, :] - proj_m[None, None, :, :]
        dists = np.linalg.norm(diff, axis=-1)
        t_arr = reaction_time + dists / max(vmax_mps, 1.0)
        # Smooth cooperative minimum via log-sum-exp
        t_min = np.min(t_arr, axis=-1, keepdims=True)
        lse = t_min[..., 0] - coop_temp * np.log(
            np.sum(np.exp(-(t_arr - t_min) / max(coop_temp, 1e-3)), axis=-1)
        )
        return lse

    t_home = _effective_arrival(h_proj_m)
    t_away = _effective_arrival(a_proj_m)

    # Logistic arrival dominance P_home in (0, 1)
    z = np.clip((t_away - t_home) / max(sigma_t, 1e-3), -30.0, 30.0)
    p_home = 1.0 / (1.0 + np.exp(-z))
    home_pct = float(np.mean(p_home) * 100.0)

    return {
        "home_prob_grid": p_home,
        "away_prob_grid": 1.0 - p_home,
        "home_control_pct": round(home_pct, 1),
        "away_control_pct": round(100.0 - home_pct, 1),
        "x_edges": x_edges,
        "y_edges": y_edges,
    }


def compute_contextual_epv(
    xt_values: np.ndarray,
    attacking_prob_grid: np.ndarray,
    attack_right: bool = True,
) -> dict:
    """Combine Markov xT (12x8) with Dynamic Pitch Control (ny x nx) -> Contextual Off-Ball EPV.

    EPV(x, y) = xT(x, y) * P_attacking_control(x, y).
    Highlights high-threat pockets of space actually controlled by the attacking team.
    """
    xt = np.asarray(xt_values, dtype=float)
    if not attack_right:
        xt = np.fliplr(xt)
    ny_pc, nx_pc = attacking_prob_grid.shape
    ny_xt, nx_xt = xt.shape

    row_idx = np.clip((np.arange(ny_pc) * ny_xt) // ny_pc, 0, ny_xt - 1)
    col_idx = np.clip((np.arange(nx_pc) * nx_xt) // nx_pc, 0, nx_xt - 1)
    xt_upsampled = xt[row_idx[:, None], col_idx[None, :]]

    epv_grid = xt_upsampled * attacking_prob_grid
    flat_best = int(np.argmax(epv_grid))
    best_r, best_c = divmod(flat_best, nx_pc)
    best_x = (best_c + 0.5) * (120.0 / nx_pc)
    best_y = (best_r + 0.5) * (80.0 / ny_pc)

    return {
        "epv_grid": epv_grid,
        "peak_epv": round(float(epv_grid[best_r, best_c]), 4),
        "mean_epv": round(float(np.mean(epv_grid)), 5),
        "optimal_pocket_xy": (round(best_x, 1), round(best_y, 1)),
    }
