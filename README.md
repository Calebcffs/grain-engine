# grain-engine

A physically based film emulation engine for photos, built around an accurate grain model.

**First target: Kodak Gold 200 shot on an Olympus XA2 and lab scanned.**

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
- Export renders at full resolution (JPEG, PNG or TIFF). A 20 MP photo takes about a minute.

## The pipeline

Each stage can be switched off in the editor.

1. **Camera** (`lens.py`): Olympus XA2 35 mm f/3.5. The aperture comes from the XA2's program line (f/3.5 at 2 s to f/14 at 1/750 s). It models vignetting, corner softness that improves when stopped down, barrel distortion, lateral colour, and veiling glare plus glow.
2. **Film** (`spectral.py`, `film.py`): each pixel's colour becomes a smooth reflectance spectrum (Jakob & Hanika 2019). That spectrum is lit by the chosen light source and multiplied by Gold 200's three layer spectral sensitivities. Then comes halation, film MTF, Gold 200's characteristic curves, inter-layer saturation effects, and Beer-Lambert dyes with the colour mask.
3. **Grain** (`render.py`): dye-cloud grain added as density fluctuations, scaled by Selwyn's law in microns of film.
4. **Scan** (`film.py`): lab-scanner inversion with auto exposure, auto colour correction and a print-like tone curve. Looks: lab scan, optical print, neutral.

Curves, sensitivities and dye densities were read from the Kodak E-7022 datasheet plots (`data/gold200.py`). Everything not on the datasheet is marked `ASSUMPTION` in the code. Steps 5-9 of the plan replace those guesses with measured values.

`tools/build_spectral_lut.py` rebuilds `data/spectral.npz` (needs `pip install -e ".[tools]"`).

## Status

Step 1 of 11 done (repo). The editor UI, a rough version of step 4 (grain), and a first datasheet-based pass of the colour, tone, lens and scan stages are working. See [PLAN.md](PLAN.md) for the plan and [docs/research.md](docs/research.md) for sources.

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
