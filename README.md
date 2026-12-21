# grain-engine

A physically based film grain engine for photos.

**First target: Kodak Gold 200.** Only the grain is in scope for now; colour, halation and vignetting come later.

## How this differs from "add noise"

Most grain filters add Gaussian noise in sRGB. Real colour-negative grain works differently:

- It is made of **dye clouds** in three emulsion layers (red-, green- and blue-sensitive), each with fast and slow sub-layers.
- It lives in **density space on the negative**, so its strength changes with exposure.
- It has a measurable **noise power spectrum**, blurred by lens, film and scanner MTF.

This engine models those steps and is calibrated against real Gold 200 scans.

## Run the editor

Double-click `grain-engine.bat` (or the **Grain Engine** desktop shortcut). It starts a local server and opens the editor in your browser at http://127.0.0.1:8765. Close the black window to stop it.

- Drop a photo in, then adjust strength, grain size and colour grain.
- Drag the split line to compare. Hold `B` to see the original.
- Judge grain at **Preview resolution: Full size** and **Zoom: 100%**. Smaller previews show finer grain per pixel, as a smaller print would.
- Export renders at full resolution (JPEG, PNG or TIFF).

The current renderer is a **rough, uncalibrated** model (see the top of `src/grain_engine/render.py`; every guessed number is marked `ASSUMPTION`). Steps 4-9 of the plan replace it with the calibrated engine.

## Status

Step 1 of 11 done (repo). The editor UI and a rough version of step 4 are working. See [PLAN.md](PLAN.md) for the plan and [docs/research.md](docs/research.md) for sources.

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
