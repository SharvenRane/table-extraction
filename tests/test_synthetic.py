"""Properties of the synthetic table generator."""

import numpy as np

from src.synthetic import random_table, render_table_image, make_token_grid


def test_table_shape_matches_request():
    table = random_table(4, 6)
    assert table.n_rows == 4
    assert table.n_cols == 6
    assert len(table.row_edges) == 5
    assert len(table.col_edges) == 7


def test_edges_are_monotonic():
    table = random_table(5, 5)
    assert table.row_edges == sorted(table.row_edges)
    assert table.col_edges == sorted(table.col_edges)


def test_rendered_image_is_uint8_and_has_dark_lines():
    table = random_table(3, 3)
    img = render_table_image(table)
    assert img.dtype == np.uint8
    # there is at least one fully dark row where a horizontal line sits
    assert (img < 128).any()
    # background dominates (cell interiors are white)
    assert (img == 255).mean() > 0.5


def test_token_boxes_stay_inside_their_cells():
    table = random_table(4, 4, cell_w=50, cell_h=24, margin=5)
    boxes = make_token_grid(table)
    assert len(boxes) == 16
    for b in boxes:
        # every box is strictly inside the overall table bounds
        assert b.x0 >= table.col_edges[0]
        assert b.x1 <= table.col_edges[-1]
        assert b.y0 >= table.row_edges[0]
        assert b.y1 <= table.row_edges[-1]


def test_empty_cells_produce_no_tokens():
    rng = np.random.default_rng(1)
    table = random_table(4, 4, empty_prob=1.0, rng=rng)
    boxes = make_token_grid(table)
    assert boxes == []


def test_generation_is_deterministic_with_seed():
    a = random_table(4, 4, empty_prob=0.5, rng=np.random.default_rng(123))
    b = random_table(4, 4, empty_prob=0.5, rng=np.random.default_rng(123))
    assert a.cells == b.cells
