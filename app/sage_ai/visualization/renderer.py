from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_VIEWS = {
    "top": "0x,0y,0z",
    "side": "-90x,0y,0z",
    "isometric": "-65x,25y,20z",
}


def _plot_atoms(ax, atoms, *, rotation: str, title: str) -> None:
    from ase.visualize.plot import plot_atoms

    plot_atoms(
        atoms,
        ax,
        rotation=rotation,
        radii=0.75,
        show_unit_cell=2,
    )
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.axis("off")


def render_structure_views(
    atoms,
    output_dir: str | Path,
    *,
    prefix: str,
    title: str = "",
    views: dict[str, str] | None = None,
) -> dict[str, str]:
    """Save reproducible top, side, and isometric JPG/PNG previews."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    selected_views = views or DEFAULT_VIEWS
    artifacts: dict[str, str] = {}
    manifest: dict[str, Any] = {"prefix": prefix, "views": {}}
    for name, rotation in selected_views.items():
        fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=160)
        _plot_atoms(ax, atoms, rotation=rotation, title=title or prefix)
        fig.tight_layout(pad=0.2)
        png = output / f"{prefix}_{name}.png"
        jpg = output / f"{prefix}_{name}.jpg"
        fig.savefig(png, dpi=160, bbox_inches="tight", facecolor="white")
        fig.savefig(
            jpg,
            dpi=160,
            bbox_inches="tight",
            facecolor="white",
            pil_kwargs={"quality": 92},
        )
        plt.close(fig)
        artifacts[f"{name}_png"] = str(png.resolve())
        artifacts[f"{name}_jpg"] = str(jpg.resolve())
        manifest["views"][name] = {"rotation": rotation, "png": str(png), "jpg": str(jpg)}

    manifest_path = output / f"{prefix}_render_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    artifacts["manifest"] = str(manifest_path.resolve())
    return artifacts


def render_comparison(
    before,
    after,
    output_path: str | Path,
    *,
    rotation: str = DEFAULT_VIEWS["isometric"],
    before_title: str = "Before",
    after_title: str = "After",
) -> str:
    """Render a same-angle, same-scale before/after comparison."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.4), dpi=160)
    _plot_atoms(axes[0], before, rotation=rotation, title=before_title)
    _plot_atoms(axes[1], after, rotation=rotation, title=after_title)

    x_limits = [axis.get_xlim() for axis in axes]
    y_limits = [axis.get_ylim() for axis in axes]
    xlim = (min(value[0] for value in x_limits), max(value[1] for value in x_limits))
    ylim = (min(value[0] for value in y_limits), max(value[1] for value in y_limits))
    for axis in axes:
        axis.set_xlim(xlim)
        axis.set_ylim(ylim)
    fig.tight_layout(pad=0.4)
    fig.savefig(
        path,
        dpi=160,
        bbox_inches="tight",
        facecolor="white",
        pil_kwargs={"quality": 92},
    )
    plt.close(fig)
    return str(path.resolve())
