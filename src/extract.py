"""Table structure detection and reconstruction.

Two detectors are provided:

``detect_separators_from_image``
    Reads a grayscale image of a ruled table and recovers the y positions of
    horizontal ruling lines and the x positions of vertical ruling lines by
    looking at row and column darkness profiles. This is a projection profile
    method: a full width dark line shows up as a strong dip in the row mean and
    a full height dark line as a strong dip in the column mean.

``detect_grid_from_tokens``
    Reads a list of token boxes (an OCR style layout) and recovers the grid by
    clustering token centers into rows and columns with one dimensional gap
    splitting. No ruling lines are needed.

Both detectors produce a :class:`GridStructure`. ``reconstruct_table`` then
assigns every token to a (row, column) bin and fills a 2D array.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from .synthetic import TokenBox


@dataclass
class GridStructure:
    """Detected grid geometry.

    ``row_edges`` are ``n_rows + 1`` y boundaries and ``col_edges`` are
    ``n_cols + 1`` x boundaries. Edges are sorted ascending.
    """

    row_edges: List[float]
    col_edges: List[float]

    @property
    def n_rows(self) -> int:
        return max(0, len(self.row_edges) - 1)

    @property
    def n_cols(self) -> int:
        return max(0, len(self.col_edges) - 1)


def _peaks_to_edges(positions: Sequence[float], min_gap: float) -> List[float]:
    """Collapse a sorted run of near duplicate positions into single edges.

    Positions within ``min_gap`` of each other are merged to their mean. This
    turns a thick ruling line (several adjacent dark pixels) into one edge.
    """
    if len(positions) == 0:
        return []
    positions = sorted(positions)
    groups: List[List[float]] = [[positions[0]]]
    for p in positions[1:]:
        if p - groups[-1][-1] <= min_gap:
            groups[-1].append(p)
        else:
            groups.append([p])
    return [float(np.mean(g)) for g in groups]


def detect_separators_from_image(
    img: np.ndarray,
    dark_threshold: int = 128,
    line_fraction: float = 0.6,
    min_gap: float = 3.0,
) -> GridStructure:
    """Recover ruling line edges from a grayscale table image.

    A horizontal ruling line is a row where most pixels are darker than
    ``dark_threshold``. A vertical ruling line is such a column. ``line_fraction``
    is the fraction of pixels that must be dark for a row or column to count as
    a line, which rejects partial strokes from cell text.
    """
    if img.ndim != 2:
        raise ValueError("expected a 2D grayscale image")
    h, w = img.shape
    dark = img < dark_threshold

    row_dark_frac = dark.mean(axis=1)  # fraction dark per row
    col_dark_frac = dark.mean(axis=0)  # fraction dark per column

    row_line_ys = [y for y in range(h) if row_dark_frac[y] >= line_fraction]
    col_line_xs = [x for x in range(w) if col_dark_frac[x] >= line_fraction]

    row_edges = _peaks_to_edges(row_line_ys, min_gap)
    col_edges = _peaks_to_edges(col_line_xs, min_gap)
    return GridStructure(row_edges=row_edges, col_edges=col_edges)


def _cluster_centers_to_edges(
    centers: Sequence[float], lo: float, hi: float
) -> List[float]:
    """Split a 1D set of coordinates into clusters and return cluster edges.

    The gap between consecutive sorted centers is examined. Gaps larger than
    half the median spacing of the *largest* gaps are treated as cluster
    boundaries. Edges are placed at cluster midpoints, with the outer two edges
    at ``lo`` and ``hi``.
    """
    centers = sorted(centers)
    if len(centers) == 0:
        return [lo, hi]
    if len(centers) == 1:
        return [lo, hi]

    diffs = np.diff(centers)
    # A robust split threshold: boundaries are gaps clearly larger than the
    # typical within cluster jitter. Use the median diff scaled up.
    median_diff = float(np.median(diffs))
    # if all centers nearly coincide median_diff can be ~0; guard it
    threshold = max(median_diff * 2.5, 1e-6)

    clusters: List[List[float]] = [[centers[0]]]
    for prev, cur, gap in zip(centers[:-1], centers[1:], diffs):
        if gap > threshold:
            clusters.append([cur])
        else:
            clusters[-1].append(cur)

    cluster_means = [float(np.mean(c)) for c in clusters]
    edges: List[float] = [lo]
    for a, b in zip(cluster_means[:-1], cluster_means[1:]):
        edges.append(0.5 * (a + b))
    edges.append(hi)
    return edges


def detect_grid_from_tokens(
    boxes: Sequence[TokenBox], pad: float = 2.0
) -> GridStructure:
    """Recover grid geometry from token boxes by clustering centers.

    Token vertical centers cluster into rows; horizontal centers cluster into
    columns. Outer edges are placed just beyond the extreme token boxes.
    """
    if len(boxes) == 0:
        return GridStructure(row_edges=[], col_edges=[])

    cys = [b.cy for b in boxes]
    cxs = [b.cx for b in boxes]
    y_lo = min(b.y0 for b in boxes) - pad
    y_hi = max(b.y1 for b in boxes) + pad
    x_lo = min(b.x0 for b in boxes) - pad
    x_hi = max(b.x1 for b in boxes) + pad

    row_edges = _cluster_centers_to_edges(cys, y_lo, y_hi)
    col_edges = _cluster_centers_to_edges(cxs, x_lo, x_hi)
    return GridStructure(row_edges=row_edges, col_edges=col_edges)


def _bin_index(value: float, edges: Sequence[float]) -> int:
    """Return the cell index whose ``[edge_i, edge_{i+1})`` span holds ``value``.

    Values at or beyond the last edge fall in the final cell; values before the
    first edge fall in the first cell. This keeps every token assignable.
    """
    n = len(edges) - 1
    for i in range(n):
        if edges[i] <= value < edges[i + 1]:
            return i
    if value < edges[0]:
        return 0
    return n - 1


def reconstruct_table(
    boxes: Sequence[TokenBox], grid: GridStructure, joiner: str = " "
) -> List[List[str]]:
    """Assign each token to a (row, col) cell and build the 2D string array.

    Multiple tokens that land in the same cell are joined left to right with
    ``joiner``. Cells with no token are empty strings. The result has shape
    ``grid.n_rows`` by ``grid.n_cols``.
    """
    n_rows = grid.n_rows
    n_cols = grid.n_cols
    table: List[List[List[TokenBox]]] = [
        [[] for _ in range(n_cols)] for _ in range(n_rows)
    ]
    if n_rows == 0 or n_cols == 0:
        return [["" for _ in range(n_cols)] for _ in range(n_rows)]

    for b in boxes:
        r = _bin_index(b.cy, grid.row_edges)
        c = _bin_index(b.cx, grid.col_edges)
        table[r][c].append(b)

    out: List[List[str]] = []
    for r in range(n_rows):
        row_out: List[str] = []
        for c in range(n_cols):
            cell_boxes = sorted(table[r][c], key=lambda t: t.cx)
            row_out.append(joiner.join(t.text for t in cell_boxes))
        out.append(row_out)
    return out
