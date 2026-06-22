"""Detecting ruling lines from a rendered table image."""

import numpy as np
import pytest

from src.synthetic import random_table, render_table_image
from src.extract import detect_separators_from_image, reconstruct_table
from src.synthetic import make_token_grid


def _approx_match(detected, truth, tol=1.5):
    assert len(detected) == len(truth)
    for d, t in zip(sorted(detected), sorted(truth)):
        assert abs(d - t) <= tol, (d, t)


@pytest.mark.parametrize("n_rows,n_cols", [(3, 4), (5, 5), (2, 7), (6, 2)])
def test_separator_count_and_position(n_rows, n_cols):
    table = random_table(n_rows, n_cols, cell_w=40, cell_h=20, margin=5)
    img = render_table_image(table, line_thickness=1)
    grid = detect_separators_from_image(img)

    # number of separators recovered equals the known grid structure
    assert grid.n_rows == n_rows
    assert grid.n_cols == n_cols
    _approx_match(grid.row_edges, table.row_edges)
    _approx_match(grid.col_edges, table.col_edges)


def test_thick_lines_collapse_to_single_edge():
    table = random_table(3, 3, cell_w=50, cell_h=25, margin=6)
    img = render_table_image(table, line_thickness=3)
    grid = detect_separators_from_image(img)
    # a 3 pixel thick line must still produce exactly one edge per separator
    assert grid.n_rows == 3
    assert grid.n_cols == 3


def test_image_grid_reconstructs_cells():
    table = random_table(4, 3, cell_w=48, cell_h=22, margin=5)
    img = render_table_image(table, line_thickness=1)
    grid = detect_separators_from_image(img)
    boxes = make_token_grid(table)
    recon = reconstruct_table(boxes, grid)
    assert recon == table.cells


def test_blank_image_has_no_lines():
    img = np.full((30, 30), 255, dtype=np.uint8)
    grid = detect_separators_from_image(img)
    assert grid.row_edges == []
    assert grid.col_edges == []


def test_rejects_non_2d_image():
    with pytest.raises(ValueError):
        detect_separators_from_image(np.zeros((4, 4, 3), dtype=np.uint8))
