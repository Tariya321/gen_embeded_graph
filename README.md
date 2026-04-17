# Minor Embedding Visualizer

This project generates a PNG visualization of embedding a complete graph $K_n$ onto a physical topology.

## Features

- Supports topologies:
  - `king`: 8-neighbor grid
  - `lattice`: 4-neighbor grid
  - `complete`: fully connected physical graph
- Uses chain-based minor embedding for `king` and `lattice` via `minorminer`
- Fixed grid columns for `king`/`lattice` (configured by `GRID_COLUMNS` in `embedding.py`)
- Two spin label modes:
  - `number`: `1, 2, 3, ...`
  - `alpha`: `A, B, C, ...`
- Image styling controls in `embedding.py`:
  - line color
  - line width
  - node size

## Requirements

- Python 3
- `matplotlib`
- `minorminer` (required for `king` and `lattice`)

Install dependencies with:

```bash
python3 -m pip install matplotlib minorminer
```

## Usage

Run from this folder:

```bash
python3 embedding.py <node_num> [--topology king|lattice|complete] [--label-mode number|alpha] [--output-dir DIR] [--prefix NAME]
```

### Examples

```bash
python3 embedding.py 8
python3 embedding.py 8 --topology king --label-mode alpha
python3 embedding.py 12 --topology lattice --output-dir ./out --prefix lattice12
python3 embedding.py 16 --topology complete
```

## Output

The script generates one PNG file:

- `<prefix>_embedding.png`

If `--prefix` is omitted, it defaults to `k<node_num>_<topology>`.

## Notes

- For `king`/`lattice`, the script may increase row count until an embedding is found.
- If no embedding is found within the configured search limit, the script raises an error.
