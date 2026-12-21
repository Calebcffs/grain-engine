# grain-engine

A physically based film grain engine for photos.

**First target: Kodak Gold 200.** Only the grain is in scope for now; colour, halation and vignetting come later.

## How this differs from "add noise"

Most grain filters add Gaussian noise in sRGB. Real colour-negative grain works differently:

- It is made of **dye clouds** in three emulsion layers (red-, green- and blue-sensitive), each with fast and slow sub-layers.
- It lives in **density space on the negative**, so its strength changes with exposure.
- It has a measurable **noise power spectrum**, blurred by lens, film and scanner MTF.

This engine models those steps and is calibrated against real Gold 200 scans.

## Status

Step 1 of 11: repo set up. See [PLAN.md](PLAN.md) for the plan and [docs/research.md](docs/research.md) for sources.

## Layout

```
src/grain_engine/   engine code (Python + NumPy reference build)
tests/              tests
docs/               research notes
```

## Dev setup

```
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -e ".[dev]"
pytest            # or double-click test.bat
```
