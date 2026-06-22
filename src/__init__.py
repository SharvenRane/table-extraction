"""Table structure extraction from synthetic document images and token grids."""

from .synthetic import (
    Table,
    TokenBox,
    render_table_image,
    make_token_grid,
    random_table,
)
from .extract import (
    detect_separators_from_image,
    detect_grid_from_tokens,
    reconstruct_table,
    GridStructure,
)

__all__ = [
    "Table",
    "TokenBox",
    "render_table_image",
    "make_token_grid",
    "random_table",
    "detect_separators_from_image",
    "detect_grid_from_tokens",
    "reconstruct_table",
    "GridStructure",
]
