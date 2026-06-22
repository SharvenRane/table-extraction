# table-extraction

Table structure extraction. Given a document image of a ruled table, or a grid
of OCR style token boxes, this recovers where the rows and columns sit and
rebuilds the table as a plain 2D array of cell strings.

The project is self contained. It generates its own synthetic tables, renders
them, detects their structure, and checks the rebuilt cells against the known
ground truth. There are no model downloads and everything runs on CPU.

## Why two input paths

A table extractor in the wild usually faces one of two situations. Sometimes it
has pixels with visible ruling lines, the kind of scan where every cell border
is drawn. Other times it has the output of an OCR pass: a bag of text tokens,
each with a bounding box, and no drawn lines at all. This repo handles both.

### Path one: ruling lines from an image

`detect_separators_from_image` reads a grayscale image and uses a projection
profile. A horizontal ruling line is a row of pixels where most of the row is
dark, so it shows up as a strong dark fraction in that row. A vertical line is
the same idea down a column. Rows and columns whose dark fraction clears a
threshold become candidate lines, and adjacent dark pixels from a thick stroke
collapse into one edge. The result is the set of row boundaries and column
boundaries.

### Path two: clustering from token boxes

`detect_grid_from_tokens` ignores pixels and works straight from token centers.
Vertical centers cluster into rows and horizontal centers cluster into columns.
The clustering is one dimensional gap splitting: sort the centers, and wherever
a gap is much larger than the typical within cluster jitter, start a new
cluster. Cell boundaries land at the midpoints between neighboring clusters.

### Reconstruction

Once the grid is known, `reconstruct_table` drops every token into the cell that
contains its center and joins any tokens that share a cell in left to right
reading order. Empty cells stay empty. The output is a list of lists of
strings, indexed `[row][col]`, ready to compare against the ground truth.

## Synthetic data

`src/synthetic.py` builds a ground truth `Table` of evenly spaced cells whose
text is `r{row}c{col}`, so a rebuilt array can be checked position by position.
From that one table it can render a ruled image and also lay out token boxes
centered inside each cell. An `empty_prob` knob blanks a fraction of the cells
to exercise sparse reconstruction.

## Layout

```
src/synthetic.py   table model, image rendering, token layout
src/extract.py     line detection, token clustering, reconstruction
tests/             pytest behavior checks
```

## Running the tests

```
python -m pytest tests/ -q
```

The suite covers separator counts and positions across several table shapes,
thick line collapsing, exact cell reconstruction from both input paths, sparse
tables with blank cells, single cell tables, multiple tokens sharing a cell,
and the empty input case. The last local run reported 25 passed.

## Install

```
pip install -r requirements.txt
```

The only runtime dependency is NumPy. Pytest is used for the tests.
