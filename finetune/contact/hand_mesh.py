"""The annotation tool's reference hand (`reference-hand-{left,right}@2`, 6173 vertices) and a 2D contact renderer.

assets/reference_hand_v2.npz holds the annotation tool's meshes. The mesh is flat (z = 0) and covers the
palm side only; the right hand is the left one mirrored in x with the same vertex IDs, so vertex i is the same
anatomical point on both hands. Drawn in the x-y plane, it shows the palm as the annotators painted it (fingers up).
"""
from functools import lru_cache
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
NUM_VERTICES = 6173


@lru_cache(None)
def reference_hand(hand: str):
    """(positions (6173, 3) flat, faces (F, 3)) for hand in {"left", "right"}."""
    d = np.load(HERE / "assets" / "reference_hand_v2.npz")
    return d[f"{hand}_flat"], d[f"{hand}_faces"]


def draw_contact(ax, hand: str, values, cmap="Reds", vmin=0.0, vmax=1.0, title=None):
    """Paint per-vertex `values` (6173,) - binary labels or probabilities - on the flat hand in a matplotlib axis."""
    import matplotlib.tri as mtri
    v, f = reference_hand(hand)
    tri = mtri.Triangulation(v[:, 0], v[:, 1], f)
    ax.tripcolor(tri, np.asarray(values, dtype=float), shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.triplot(tri, lw=0.05, color="0.6", alpha=0.4)
    ax.set_aspect("equal"); ax.axis("off")
    if title: ax.set_title(title, fontsize=8)


def vertex_mask(vertices) -> np.ndarray:
    """Space-separated vertex string or index list -> (6173,) float mask."""
    idx = np.fromiter(map(int, vertices.split()), np.int64) if isinstance(vertices, str) else np.asarray(vertices)
    m = np.zeros(NUM_VERTICES, np.float32); m[idx] = 1
    return m
