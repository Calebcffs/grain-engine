# Research notes

## Physical model
- Colour negative film: grain is dye clouds formed around developed silver, which is then bleached away. There are 3 colour layers, each split into fast (large grain) and slow (fine grain) sub-layers.
- Grain is a property of the negative's optical density. Granularity varies with density level. It is not uniform across tones.
- The scan or print pipeline (lens MTF, scanner MTF, sampling) shapes the visible grain. Sampling grain at scanner resolution can alias ("grain aliasing").

## Kodak Gold 200 numbers
- Print Grain Index (PGI): **44** for a 4x6 print from 35 mm (4.4x), **64** for 8x10. 120 format: 33 / 44 / 64 at 2.6x / 4.4x / 8.8x. A PGI of 25 is roughly the visual threshold of graininess.
- Kodak replaced RMS granularity with PGI on this sheet, so no RMS figure is published.
- Comparisons (from a review, not Kodak data; verify before use): Portra 160 about 28, Portra 400 about 37, Ultramax 400 about 46.
- Source: [Kodak E-7022 technical data](https://www.kodakprofessional.com/sites/default/files/wysiwyg/pro/resources/E7022%20Gold%20tech%20sheet.pdf). It also has the characteristic curves and spectral sensitivity used in step 5.

## Rendering literature
- Newson, Delon, Galerne et al. (2017), *A Stochastic Film Grain Model for Resolution-Independent Rendering*, Computer Graphics Forum. A Boolean model: grains are discs from a Poisson process, rendered by Monte Carlo at any resolution. [Eurographics](https://diglib.eg.org:443/handle/10.1111/cgf13159), [HAL](https://hal.archives-ouvertes.fr/hal-01358392)
- Newson et al. (2017), *Realistic Film Grain Rendering*, IPOL. Implementation details for reproducing the algorithm. [PDF](https://www.ipol.im/pub/art/2017/192/article.pdf)
- Newson et al. (2017), *Analysis of a Physically Realistic Film Grain Model, and a Gaussian Film Grain Synthesis Algorithm*. Gives the mean and covariance of the grain texture. [HAL](https://hal.archives-ouvertes.fr/hal-01494123)
- Zhang, Dorsey, Rushmeier (2023), ACM Transactions on Graphics. Derives rendering statistics analytically from the same Boolean model, about 10^6x faster than Monte Carlo, and estimates parameters from real scans. [DOI 10.1145/3592127](https://doi.org/10.1145/3592127)

## Measurement (step 2)
- Noise power spectrum (NPS / Wiener spectrum) of flat patches.
- RMS granularity vs mean density, per channel.
- Cross-channel correlation of the grain.
