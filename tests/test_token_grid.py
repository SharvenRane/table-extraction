"""Detecting grid structure from token boxes and reconstructing the table."""

import numpy as np
import pytest

from src.synthetic import random_table, make_token_grid, TokenBox
from src.extract import detect_grid_from_tokens, reconstruct_table


@pytest.mark.parametrize("n_rows,n_cols", [(3, 4), (5, 5), (2, 6), (7, 3)])
def test_token_grid_recovers_structure(n_rows, n_cols):
    table = random_table(n_rows, n_cols, cell_w=45, cell_h=22, margin=5)
    boxes = make_token_grid(table)
    grid = detect_grid_from_tokens(boxes)
    assert grid.n_rows == n_rows
    assert grid.n_cols == n_cols


@pytest.mark.parametrize("n_rows,n_cols", [(3, 4), (5, 5), (4, 6)])
def test_token_grid_reconstructs_cells_exactly(n_rows, n_cols):
    table = random_table(n_rows, n_cols, cell_w=45, cell_h=22, margin=5)
    boxes = make_token_grid(table)
    grid = detect_grid_from_tokens(boxes)
    recon = reconstruct_table(boxes, grid)
    assert recon == table.cells


def test_sparse_table_reconstructs_with_blanks():
    rng = np.random.default_rng(7)
    table = random_table(
        5, 5, cell_w=45, cell_h=22, margin=5, empty_prob=0.3, rng=rng
    )
    boxes = make_token_grid(table)
    grid = detect_grid_from_tokens(boxes)
    recon = reconstruct_table(boxes, grid)
    # every non empty ground truth cell must reappear in the right place
    for r in range(table.n_rows):
        for c in range(table.n_cols):
            if table.cells[r][c] != "":
                assert recon[r][c] == table.cells[r][c]


def test_empty_input_gives_empty_grid():
    grid = detect_grid_from_tokens([])
    assert grid.row_edges == []
    assert grid.col_edges == []
    assert reconstruct_table([], grid) == []


def test_single_cell_table():
    table = random_table(1, 1, cell_w=40, cell_h=20, margin=5)
    boxes = make_token_grid(table)
    grid = detect_grid_from_tokens(boxes)
    assert grid.n_rows == 1
    assert grid.n_cols == 1
    assert reconstruct_table(boxes, grid) == table.cells


def test_multiple_tokens_in_one_cell_joined_in_reading_order():
    # two tokens horizontally separated but inside the same single cell
    boxes = [
        TokenBox("hello", 10, 10, 30, 20),
        TokenBox("world", 35, 10, 55, 20),
    ]
    grid = detect_grid_from_tokens(boxes)
    # the two near aligned tokens should collapse to one row and one column
    recon = reconstruct_table(boxes, grid)
    flat = [c for row in recon for c in row]
    assert "hello world" in flat
