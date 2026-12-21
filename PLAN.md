# Plan: physically based film grain engine (target: Kodak Gold 200)

## What the research says realistic grain needs
- Colour negative grain is **dye clouds**, not silver: 3 emulsion layers (R/G/B-sensitive), each with fast + slow sub-layers of different grain sizes. So: 3 independent grain fields, never one mono noise.
- Grain lives in **density space on the negative**, then gets inverted by the print/scan. Grain strength depends on exposure level (it peaks in particular tones and is not flat). Adding noise in sRGB looks fake.
- The best model is the **Boolean model** (Newson, Delon, Galerne 2017): random discs placed by Poisson process, rendered at any resolution. Zhang, Dorsey, Rushmeier (2023) derive its statistics analytically, about 10^6x faster, and fit parameters from real scans.
- Gold 200 target: Kodak gives **Print Grain Index 44** (4x6 from 35mm) and 64 (8x10). Ultramax 400 is about 46 and Portra 400 about 37 (review figures). The calibration has to land on these.
- The scan pipeline is part of the look: lens and scanner MTF blur the grain, and pixel sampling can alias it ("grain aliasing"). Both have to be modelled.

## Steps
1. Create the repo `grain-engine` (public GitHub, Python + NumPy reference build, README with the sources above).
2. Build the measurement tools first: noise power spectrum (NPS), RMS granularity vs density, cross-channel correlation. Without these, "accurate" can't be checked.
3. Gather reference data: Gold 200 scans of flat grey targets at several exposures (a step wedge). Best: shoot our own roll plus a high-res scan. Fallback: published scans.
4. Reference renderer: Boolean-model Monte Carlo per layer (slow, used as the ground truth).
5. Exposure → density: use the Gold 200 characteristic curves (from the E-7022 sheet) to map image values to per-layer grain density.
6. Layer stack: fast/slow sub-layers per colour, dye-cloud shape (soft-edged, not hard discs), inter-layer crosstalk.
7. Optics: apply the film MTF and a selectable scanner/print MTF, with resolution independence (grain size fixed in microns, not pixels).
8. Fast renderer: the analytic/Gaussian method (Zhang 2023 style) matched to the Monte Carlo output by NPS.
9. Calibration: fit grain radius, size distribution and density per layer until the NPS and granularity-vs-density curves match the reference scans, then check the PGI-equivalent against 44.
10. Validation: A/B blind tests (real scan vs engine) and numeric error on NPS, histograms and colour correlation.
11. Later: GPU shader port and other stocks via a parameter file.

## Added 2026-12-21: full Gold 200 + Olympus XA2 look
A first datasheet-based pass of the other stages is in. It covers spectral colour response, characteristic curves, dyes and masking, halation, lab scan inversion, and the XA2 lens (vignetting, softness, distortion, lateral colour, flare). Calibration targets to add alongside step 9:
- Colour: shoot a colour checker on Gold 200 with an XA2, lab scan it, and fit the ASSUMPTION values (masking residual, inter-layer strength, scanner bands, look offsets).
- Lens: photograph a flat evenly lit wall with the XA2 at known light levels for vignetting, and a star or edge chart for corner softness.
- Halation: shoot a point light at night.

## Time estimates
- Steps 1–2: about 2 hours. Steps 4–7: 2–3 sessions. Steps 8–9: 2–3 sessions. Step 3 depends on getting film shot and scanned.

