# Detectors

```python
det = fc.Detector(s, "CsI-784-micrometer")
```

A `fc.Detector` describes how a real flat-panel detector responds to the beam. Each detector in `fastcat/data/Detectors` was simulated with Monte Carlo at a set of energies from 10 keV to 6 MeV. Each simulation stores:

- the **energy deposited** in the detector per incident photon, which sets how efficiently each energy is detected, and
- the **optical spread function**, which describes how the signal of a single photon spreads over neighbouring pixels.

`Detector(spectrum, name)` weights these with the spectrum, so build the detector with the same spectrum you simulate with. The names give the material and pixel pitch; the [data catalog](../reference/data.md#detectors) lists them all, and `fc.list_detectors()` prints them.

| Material | Typical use |
|---|---|
| `CsI` | Caesium iodide flat panels for kV imaging |
| `CWO` | Cadmium tungstate (CdWO₄) scintillators |
| `CuGOS` | Copper plate with gadolinium oxysulfide: MV portal imagers (EPIDs) |
| `CZT` | Cadmium zinc telluride direct-conversion (photon-counting) detectors |

## Match the geometry to the detector

The detector's pixel pitch is `det.pitch` (in mm). The simulated detector pixel size comes from the phantom's geometry, `phantom.geomet.dDetector`, so keep the two consistent. For example, a 392 µm detector with the same field of view as the default 784 µm one:

```python
det = fc.Detector(s, "CsI-392-micrometer")
phantom = fc.Catphan_404(pitch=0.392)
phantom.geomet.nDetector = phantom.geomet.nDetector * 2   # twice as many, half the size
phantom.geomet.sDetector = phantom.geomet.nDetector * phantom.geomet.dDetector
```

## Focal spot

```python
det.add_focal_spot(1.2)   # 1.2 mm focal spot
```

This adds a Gaussian blur for the X-ray tube's focal spot, scaled to the scan geometry during the simulation.

## Spread function and MTF

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2)
det.get_plot(ax[0])             # optical spread function (log scale)
det.get_plot_mtf_real(ax[1])    # MTF; also sets det.freq (1/mm) and det.mtf
```

The MTF is calculated from a simulated slanted line image, which is how MTFs are measured. The [detector example](../examples/detectors.md) compares several detectors and focal spot sizes.

## Turning the detector response off

`return_projs` has two switches for testing:

- `convolve_on=False` removes the optical blur (a perfectly sharp detector).
- `test_intensity=True` simulates an ideal photon-counting detector. Instead of storing projections, it returns the photon counts reaching the detector.
