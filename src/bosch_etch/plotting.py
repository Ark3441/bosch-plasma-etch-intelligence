from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import pandas as pd
from scipy.interpolate import griddata


def _interpolated_grid(wafer: pd.DataFrame, value_col: str, grid_size: int = 241):
    axis = np.linspace(-100.0, 100.0, grid_size)
    xx, yy = np.meshgrid(axis, axis)
    points = wafer[["x_mm", "y_mm"]].to_numpy(dtype=float)
    values = wafer[value_col].to_numpy(dtype=float)
    zz = griddata(points, values, (xx, yy), method="linear")
    zz[(xx**2 + yy**2) > 100.0**2] = np.nan
    return xx, yy, zz


def plot_wafer_map(
    wafer: pd.DataFrame,
    value_col: str,
    title: str,
    colorbar_label: str,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    output_path: Path | None = None,
):
    xx, yy, zz = _interpolated_grid(wafer, value_col)
    fig, ax = plt.subplots(figsize=(7.2, 6.2), constrained_layout=True)
    levels = np.linspace(
        np.nanmin(zz) if vmin is None else vmin,
        np.nanmax(zz) if vmax is None else vmax,
        18,
    )
    contour = ax.contourf(xx, yy, zz, levels=levels, cmap=cmap, extend="both")
    ax.contour(xx, yy, zz, levels=levels, colors="black", linewidths=0.35, alpha=0.55)
    ax.scatter(
        wafer["x_mm"],
        wafer["y_mm"],
        s=23,
        facecolors="none",
        edgecolors="white",
        linewidths=0.9,
        label="Measured point",
        zorder=4,
    )
    missing = wafer["postox_original_missing"]
    if missing.any():
        ax.scatter(
            wafer.loc[missing, "x_mm"],
            wafer.loc[missing, "y_mm"],
            marker="x",
            s=35,
            color="black",
            linewidths=1.1,
            label="Original post-oxide missing",
            zorder=5,
        )
    ax.add_patch(Circle((0, 0), 100, fill=False, color="#222222", linewidth=1.6, zorder=6))
    ax.set(xlim=(-110, 110), ylim=(-110, 110), xlabel="X (mm)", ylabel="Y (mm)", title=title)
    ax.set_aspect("equal")
    ax.grid(alpha=0.18)
    fig.colorbar(contour, ax=ax, label=colorbar_label, shrink=0.86)
    if missing.any():
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    return fig, ax


def plot_radial_profile(wafer: pd.DataFrame, output_path: Path | None = None):
    ordered = wafer.sort_values("radius_mm")
    fig, ax = plt.subplots(figsize=(7.4, 4.6), constrained_layout=True)
    ax.scatter(ordered["radius_mm"], ordered["si_etch"], color="#176B87", alpha=0.78)
    bins = pd.cut(ordered["radius_mm"], bins=[-0.1, 38, 70, 101], labels=["Center", "Middle", "Edge"])
    means = ordered.groupby(bins, observed=True)["si_etch"].mean()
    colors = {"Center": "#35A29F", "Middle": "#F2BE22", "Edge": "#E74646"}
    for label, mean in means.items():
        ax.axhline(mean, color=colors[str(label)], linewidth=1.5, alpha=0.8, label=f"{label} mean {mean:.3f}")
    ax.axvline(38, color="#666666", linestyle="--", linewidth=1)
    ax.axvline(70, color="#666666", linestyle="--", linewidth=1)
    ax.set(xlabel="Radius (mm)", ylabel="Si etch depth (um)", title=f"Radial profile: {wafer['wafer_id'].iloc[0]}")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, ncol=3, fontsize=8)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    return fig, ax
