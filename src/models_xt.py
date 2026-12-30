"""Exploratory position-based Expected Threat on a StatsBomb 120 x 80 pitch.

Equation: V = p_shot * p_goal_given_shot + p_move * T_success @ V.
Failed moves remain in the denominator and lead to zero future value.
Only successful, in-bounds passes/carries receive delta xT = V(end)-V(start).
This is descriptive on the fitted corpus, not an independently validated model.
Reference: https://mplsoccer.readthedocs.io/en/latest/gallery/tutorials/plot_xt.html
"""

import numpy as np
import pandas as pd

PITCH_LENGTH, PITCH_WIDTH = 120.0, 80.0


def grid_cells(x, y, nx=12, ny=8):
    """Row-major cells (y * nx + x); invalid/outside coordinates return -1."""
    if nx <= 0 or ny <= 0:
        raise ValueError("Grid dimensions must be positive.")
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x <= PITCH_LENGTH) & (y >= 0) & (y <= PITCH_WIDTH)
    result = np.full(x.shape, -1, dtype=int)
    ix = np.minimum((x[valid] / PITCH_LENGTH * nx).astype(int), nx - 1)
    iy = np.minimum((y[valid] / PITCH_WIDTH * ny).astype(int), ny - 1)
    result[valid] = iy * nx + ix
    return result


def prepare_xt_actions(events, nx=12, ny=8):
    """Select shots, passes and carries; include set plays, exclude shootouts.

    StatsBomb coordinates are used in each acting team's attacking direction.
    Unknown pass outcomes (a missing outcome column) raise rather than imply success.
    Missing or off-pitch move endpoints are treated as unscorable transitions.
    """
    required = ["type.name", "x", "y", "period", "match_id"]
    if any(c not in events for c in required):
        raise ValueError(f"xT requires columns: {required}")
    actions = events.loc[
        events["type.name"].isin(["Shot", "Pass", "Carry"]) & events["period"].isin([1, 2, 3, 4])
    ].copy()
    passes = actions["type.name"].eq("Pass")
    shots = actions["type.name"].eq("Shot")
    carries = actions["type.name"].eq("Carry")
    if passes.any() and "pass.outcome.name" not in events:
        raise ValueError("Pass outcomes are required to distinguish completed passes.")
    if shots.any() and "shot.outcome.name" not in events:
        raise ValueError("Shot outcomes are required to fit xT.")
    actions["start_cell"] = grid_cells(actions["x"], actions["y"], nx, ny)
    actions["end_x"] = np.nan
    actions["end_y"] = np.nan
    for kind, prefix in [("Pass", "pass"), ("Carry", "carry")]:
        mask = actions["type.name"].eq(kind)
        end_column = f"{prefix}.end_location"
        if end_column in actions:
            for axis, index in [("x", 0), ("y", 1)]:
                actions.loc[mask, f"end_{axis}"] = actions.loc[mask, end_column].apply(
                    lambda loc: loc[index] if isinstance(loc, (list, tuple)) and len(loc) >= 2 else np.nan
                )
    actions["end_cell"] = grid_cells(actions["end_x"], actions["end_y"], nx, ny)
    outcomes = actions.get("pass.outcome.name", pd.Series(index=actions.index, dtype=object))
    actions["successful_move"] = (
        ((passes & outcomes.isna()) | carries) & actions["end_cell"].ge(0) & actions["start_cell"].ge(0)
    )
    goal_outcomes = actions.get("shot.outcome.name", pd.Series(index=actions.index, dtype=object))
    actions["goal"] = shots & goal_outcomes.eq("Goal")
    return actions.reset_index(drop=True)


def fit_xt(actions, nx=12, ny=8, tolerance=1e-9, max_iter=2000):
    """Fit the minimal nonnegative fixed point and expose all counts/probabilities."""
    if tolerance <= 0 or max_iter < 1:
        raise ValueError("Positive tolerance and max_iter are required.")
    size = nx * ny
    valid = actions.loc[actions["start_cell"].ge(0)].copy()
    if valid.empty:
        raise ValueError("No in-bounds xT actions to fit.")
    starts = valid["start_cell"].to_numpy(dtype=int)
    is_shot = valid["type.name"].eq("Shot").to_numpy()
    totals = np.bincount(starts, minlength=size).astype(float)
    shots = np.bincount(starts[is_shot], minlength=size).astype(float)
    goals = np.bincount(starts[valid["goal"].to_numpy(dtype=bool)], minlength=size).astype(float)
    move_attempts = totals - shots
    transition_counts = np.zeros((size, size))
    successful = valid.loc[valid["successful_move"]]
    np.add.at(
        transition_counts, (successful["start_cell"].to_numpy(dtype=int), successful["end_cell"].to_numpy(dtype=int)), 1
    )

    def divide(numerator, denominator):
        return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator > 0)

    shot_probability = divide(shots, totals)
    move_probability = divide(move_attempts, totals)
    goal_probability = divide(goals, shots)
    transition = divide(transition_counts, move_attempts[:, None])
    reward = shot_probability * goal_probability
    continuation = move_probability[:, None] * transition
    values = np.zeros(size)
    for iteration in range(1, max_iter + 1):
        updated = reward + continuation @ values
        delta = float(np.max(np.abs(updated - values)))
        values = updated
        if delta <= tolerance:
            break
    else:
        raise RuntimeError("xT did not converge; no model exported.")
    residual = float(np.max(np.abs(values - (reward + continuation @ values))))
    if not np.isfinite(values).all() or np.any(values < -tolerance) or np.any(values > 1 + tolerance):
        raise ValueError("Invalid xT probabilities.")
    return {
        "nx": nx,
        "ny": ny,
        "pitch_length": PITCH_LENGTH,
        "pitch_width": PITCH_WIDTH,
        "values": values.reshape(ny, nx).tolist(),
        "action_counts": totals.reshape(ny, nx).astype(int).tolist(),
        "shot_probability": shot_probability.reshape(ny, nx).tolist(),
        "move_probability": move_probability.reshape(ny, nx).tolist(),
        "goal_given_shot_probability": goal_probability.reshape(ny, nx).tolist(),
        "move_success_transition": transition.tolist(),
        "iterations": iteration,
        "tolerance": tolerance,
        "bellman_residual": residual,
        "converged": True,
        "supported_cells": int(np.count_nonzero(totals)),
        "actions_used": len(valid),
        "shots_used": int(shots.sum()),
        "goals_used": int(goals.sum()),
        "move_attempts": int(move_attempts.sum()),
        "successful_moves": len(successful),
        "invalid_starts": int(len(actions) - len(valid)),
        "limitations": "Exploratory descriptive model fitted on a small corpus; set plays included; no independent predictive validation.",
        "reference": "https://mplsoccer.readthedocs.io/en/latest/gallery/tutorials/plot_xt.html",
    }


def score_xt_moves(actions, model):
    """Score completed moves only, retaining signed delta xT (including negatives)."""
    successful = actions.loc[
        actions["successful_move"] & actions["start_cell"].ge(0) & actions["end_cell"].ge(0)
    ].copy()
    values = np.asarray(model["values"]).ravel()
    successful["xt_start"] = values[successful["start_cell"].to_numpy(dtype=int)]
    successful["xt_end"] = values[successful["end_cell"].to_numpy(dtype=int)]
    successful["xt_added"] = successful["xt_end"] - successful["xt_start"]
    return successful
