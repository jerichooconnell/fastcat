# Detectors

Look at a detector's optical spread function, compare the MTFs of several detectors, and see the effect of the focal spot. Script: {download}`02_detectors.py`.

```{figure} figures/detector_osf.png
:alt: Optical spread function of the CsI-784-micrometer detector
:width: 55%
Optical spread function of the 784 µm CsI flat panel for a 120 kVp beam (log scale). Most of the signal stays in the central pixel, but the long tails lower the MTF.
```

```{figure} figures/detector_mtf.png
:alt: MTF curves of four detectors
:width: 80%
MTFs for a 120 kVp beam. Smaller pixels resolve finer detail, and at the same 784 µm pitch the CdWO₄ (CWO) detector is sharper than CsI.
```

```{figure} figures/detector_focal_spot.png
:alt: MTF of the CsI-392-micrometer detector with focal spot blur
:width: 80%
MTF of the 392 µm CsI panel after `add_focal_spot`. This plot applies the focal spot blur directly at the detector; in a simulation its width is scaled by the geometry (DSO/DSD), so the effect on the images is smaller.
```

```{literalinclude} 02_detectors.py
:language: python
```
