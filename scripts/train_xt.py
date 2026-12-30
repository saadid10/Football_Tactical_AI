"""Fit and export exploratory xT and scored moves from the existing local corpus.

Run: python -m scripts.train_xt
"""

import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.data_loader import ROOT, STATSBOMB, load_match_catalog, load_events
from src.models_xt import prepare_xt_actions, fit_xt, score_xt_moves


def run_pipeline():
    catalog = load_match_catalog().sort_values("match_id")
    events = pd.concat([load_events(int(mid)) for mid in catalog.match_id], ignore_index=True)
    actions = prepare_xt_actions(events)
    model = fit_xt(actions)
    model["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    model["match_ids"] = [int(mid) for mid in catalog.match_id]
    model["event_files_sha256"] = {
        str(mid): hashlib.sha256((STATSBOMB / "events" / f"{mid}.json").read_bytes()).hexdigest()
        for mid in catalog.match_id
    }
    scored = score_xt_moves(actions, model)
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "xt_model.json").write_text(json.dumps(model, indent=2, allow_nan=False), encoding="utf-8")
    columns = [
        "id",
        "match_id",
        "minute",
        "team.name",
        "player.name",
        "type.name",
        "x",
        "y",
        "end_x",
        "end_y",
        "xt_start",
        "xt_end",
        "xt_added",
    ]
    scored[[c for c in columns if c in scored]].to_csv(reports / "xt_scored_moves.csv", index=False)
    players = (
        scored.groupby(["player.name", "team.name"], dropna=False)
        .agg(
            successful_moves=("xt_added", "size"),
            net_xt=("xt_added", "sum"),
            positive_xt=("xt_added", lambda values: values.clip(lower=0).sum()),
        )
        .reset_index()
        .sort_values("net_xt", ascending=False)
    )
    players.to_csv(reports / "xt_player_totals.csv", index=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mplsoccer import Pitch

    pitch = Pitch(pitch_type="statsbomb", line_zorder=2)
    fig, ax = pitch.draw(figsize=(10, 6))
    mesh = ax.pcolormesh(
        np.linspace(0, 120, model["nx"] + 1),
        np.linspace(0, 80, model["ny"] + 1),
        np.asarray(model["values"]),
        cmap="YlOrRd",
        shading="flat",
        zorder=1,
    )
    fig.colorbar(mesh, ax=ax, label="xT (fitted corpus, exploratory)")
    ax.set_title(f"Expected Threat — 12 x 8 — {len(catalog)} matches")
    fig.savefig(reports / "xt_heatmap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(
        json.dumps(
            {
                k: model[k]
                for k in [
                    "actions_used",
                    "shots_used",
                    "goals_used",
                    "move_attempts",
                    "successful_moves",
                    "supported_cells",
                    "iterations",
                    "bellman_residual",
                ]
            },
            indent=2,
        )
    )
    return model


if __name__ == "__main__":
    run_pipeline()
