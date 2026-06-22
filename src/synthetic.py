"""Synthetic table generation.

This module builds tables two ways that mirror the two common inputs to a
table structure extractor:

1. A rendered grayscale image with black ruling lines drawn between rows and
   columns. This is the pixel input that a line based detector consumes.
2. A list of token boxes, where every cell text is placed at a known pixel
   location. This is the layout token input that a grid clustering detector
   consumes (similar to what an OCR engine would hand off).

Both representations are generated from the same ground truth ``Table`` so a
test can render, detect, and compare against the original cells.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np


@dataclass
class Table:
    """Ground truth table: a 2D array of cell strings plus its geometry.

    ``cells[r][c]`` is the text in row ``r``, column ``c``.
    ``col_edges`` has ``n_cols + 1`` x positions of the vertical ruling lines.
    ``row_edges`` has ``n_rows + 1`` y positions of the horizontal ruling lines.
    """

    cells: List[List[str]]
    row_edges: List[int]
    col_edges: List[int]

    @property
    def n_rows(self) -> int:
        return len(self.cells)

    @property
    def n_cols(self) -> int:
        return len(self.cells[0]) if self.cells else 0


@dataclass
class TokenBox:
    """A single text token with an axis aligned pixel bounding box."""

    text: str
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)


def _build_edges(n: int, cell_size: int, margin: int) -> List[int]:
    """Return ``n + 1`` evenly spaced edge coordinates starting at ``margin``."""
    return [margin + i * cell_size for i in range(n + 1)]


def render_table_image(
    table: Table,
    line_thickness: int = 1,
    line_value: int = 0,
    background_value: int = 255,
) -> np.ndarray:
    """Render ``table`` as a grayscale image with dark ruling lines.

    The returned array is ``uint8`` with shape ``(H, W)``. Horizontal lines are
    drawn at every ``row_edge`` and vertical lines at every ``col_edge``. Cell
    interiors are left at ``background_value`` so the only structure in the
    image is the grid itself, which is exactly what a ruling line detector keys
    on.
    """
    h = table.row_edges[-1] + 1
    w = table.col_edges[-1] + 1
    img = np.full((h, w), background_value, dtype=np.uint8)

    half = line_thickness // 2
    for y in table.row_edges:
        lo = max(0, y - half)
        hi = min(h, y + half + 1)
        img[lo:hi, table.col_edges[0] : table.col_edges[-1] + 1] = line_value
    for x in table.col_edges:
        lo = max(0, x - half)
        hi = min(w, x + half + 1)
        img[table.row_edges[0] : table.row_edges[-1] + 1, lo:hi] = line_value
    return img


def make_token_grid(table: Table) -> List[TokenBox]:
    """Place each cell text as a token box centered inside its cell.

    Empty cells produce no token, which mirrors a sparse OCR result. Token box
    sizes scale with the text length so boxes never collide with the cell
    borders.
    """
    boxes: List[TokenBox] = []
    for r in range(table.n_rows):
        y0e, y1e = table.row_edges[r], table.row_edges[r + 1]
        for c in range(table.n_cols):
            text = table.cells[r][c]
            if text == "":
                continue
            x0e, x1e = table.col_edges[c], table.col_edges[c + 1]
            cx = 0.5 * (x0e + x1e)
            cy = 0.5 * (y0e + y1e)
            cell_w = x1e - x0e
            cell_h = y1e - y0e
            # token width grows with text length but stays inside the cell
            tw = min(cell_w - 4, max(6, 6 * len(text)))
            th = min(cell_h - 4, 10)
            bx0 = int(round(cx - tw / 2))
            bx1 = int(round(cx + tw / 2))
            by0 = int(round(cy - th / 2))
            by1 = int(round(cy + th / 2))
            boxes.append(TokenBox(text, bx0, by0, bx1, by1))
    return boxes


def random_table(
    n_rows: int,
    n_cols: int,
    cell_w: int = 40,
    cell_h: int = 20,
    margin: int = 5,
    empty_prob: float = 0.0,
    rng: np.random.Generator | None = None,
) -> Table:
    """Construct a ground truth table with deterministic, readable cell text.

    Cell text is ``"r{row}c{col}"`` so the reconstructed array can be checked
    against the original positions exactly. With ``empty_prob > 0`` a fraction
    of cells are blanked to exercise sparse reconstruction.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    cells: List[List[str]] = []
    for r in range(n_rows):
        row: List[str] = []
        for c in range(n_cols):
            if empty_prob > 0 and rng.random() < empty_prob:
                row.append("")
            else:
                row.append(f"r{r}c{c}")
        cells.append(row)
    row_edges = _build_edges(n_rows, cell_h, margin)
    col_edges = _build_edges(n_cols, cell_w, margin)
    return Table(cells=cells, row_edges=row_edges, col_edges=col_edges)
