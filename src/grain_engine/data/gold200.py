"""Kodak Gold 200 data, read by eye from the curves in Kodak publication E-7022
(Kodak Alaris, revised 06-23), page 4. Values are estimates from the plots,
good to roughly +/-0.05 density, +/-5 nm and +/-0.1 log sensitivity.

Anything not on the datasheet is marked ASSUMPTION.
"""

# --- Characteristic curves --------------------------------------------------
# Status M density vs log exposure (lux-seconds), daylight exposure.
# "Log H Ref: -1.14" is the exposure of a normally exposed 18% grey card.
LOG_H = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0]
CURVE_R = [0.27, 0.30, 0.45, 0.72, 1.00, 1.27, 1.52, 1.72, 1.84]
CURVE_G = [0.67, 0.70, 0.85, 1.12, 1.42, 1.72, 2.00, 2.18, 2.30]
CURVE_B = [1.00, 0.98, 1.18, 1.47, 1.80, 2.10, 2.40, 2.60, 2.75]
LOG_H_REF = -1.14

# --- Spectral sensitivity -----------------------------------------------------
# log10 sensitivity (1 / erg cm^-2 to reach D = 0.2 above D-min), per layer.
# (wavelength nm, log sensitivity). Below 0.0 the datasheet plot stops; the
# tails below that are ASSUMPTION (fall off to -2, i.e. negligible).
SENS_YELLOW_LAYER = [  # blue-sensitive
    (350, -1.0), (360, 0.3), (367, 0.84), (380, 1.30), (390, 1.75), (400, 2.00),
    (410, 2.10), (420, 2.12), (430, 2.10), (440, 2.15), (450, 2.18), (460, 2.30),
    (466, 2.34), (472, 2.00), (478, 1.20), (485, 0.00), (495, -1.2), (510, -2.0),
    (730, -2.0),
]
SENS_MAGENTA_LAYER = [  # green-sensitive (with a small blue lobe)
    (370, -1.0), (380, 0.20), (390, 0.90), (397, 1.23), (410, 1.10), (425, 0.98),
    (443, 0.91), (460, 0.91), (475, 0.90), (482, 0.40), (490, 0.20), (500, 0.70),
    (510, 1.00), (519, 1.20), (535, 1.95), (548, 2.24), (563, 1.95), (580, 1.18),
    (590, 0.60), (597, 0.00), (610, -1.5), (630, -2.0), (730, -2.0),
]
SENS_CYAN_LAYER = [  # red-sensitive (with a small blue lobe)
    (380, -1.0), (390, 0.30), (400, 0.62), (420, 0.35), (442, 0.00), (460, -1.0),
    (480, -0.6), (490, 0.00), (510, 0.30), (527, 0.50), (545, 0.65), (560, 0.90),
    (575, 1.30), (590, 1.60), (610, 1.85), (625, 2.00), (640, 2.15), (650, 2.22),
    (660, 2.10), (670, 1.60), (680, 1.20), (694, 0.79), (705, 0.0), (715, -1.0),
    (730, -2.0),
]

# --- Spectral dye density -----------------------------------------------------
# Diffuse spectral density, 400-700 nm every 10 nm (380/390 and 710-730 are
# flat extrapolations: ASSUMPTION).
DYE_WL = list(range(380, 731, 10))
D_MIN = [0.70, 0.74,
         0.78, 0.85, 0.92, 0.97, 0.98, 0.97, 0.92, 0.85, 0.77, 0.70,
         0.67, 0.66, 0.65, 0.65, 0.65, 0.64, 0.62, 0.57, 0.48, 0.38,
         0.30, 0.26, 0.24, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.30,
         0.30, 0.30, 0.30, 0.30]
D_MIDSCALE_NEUTRAL = [1.10, 1.18,
                      1.28, 1.50, 1.68, 1.78, 1.83, 1.82, 1.75, 1.65, 1.50, 1.40,
                      1.37, 1.38, 1.42, 1.47, 1.51, 1.50, 1.40, 1.22, 1.02, 0.85,
                      0.75, 0.71, 0.73, 0.80, 0.88, 0.97, 1.04, 1.10, 1.15, 1.17,
                      1.17, 1.16, 1.15, 1.14]

# --- Not on the datasheet -------------------------------------------------------
# ASSUMPTION: Status M densitometer responses, approximated as Gaussians
# (peak nm, sigma nm). Close to the ISO 5-3 Status M peaks.
STATUS_M = {"R": (650, 16), "G": (535, 16), "B": (445, 14)}
# ASSUMPTION: lab film scanner channel responses (narrow-band LED/CCD), as Gaussians.
SCANNER = {"R": (655, 20), "G": (540, 20), "B": (450, 18)}
# ASSUMPTION: strength of inter-layer (DIR coupler) effects. Kodak markets Gold
# for "saturated colors"; 0.2 is a typical-looking value for consumer C-41 films.
INTERIMAGE = 0.20
# ASSUMPTION: film MTF as a Gaussian blur (sigma in microns). E-7022 has no MTF
# plot; ~4 um gives ~50% response near 40 cycles/mm, typical for ISO 200 C-41.
MTF_SIGMA_UM = 4.0
# ASSUMPTION: halation. Gold has an anti-halation layer, so this is weak.
HALATION_SIGMA_UM = 120.0
HALATION_RED = 0.012
HALATION_GREEN = 0.004
# ASSUMPTION: colour masking. The orange mask (coloured couplers used up as dye
# forms) is designed to cancel the dyes' unwanted absorptions in printing
# density. The residual fraction left over after masking:
MASK_RESIDUAL = 0.25
