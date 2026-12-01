"""
Detector response: optical spread functions and MTFs of the included
detector models, and the effect of the focal spot.

Usage:  python 02_detectors.py [output_folder]
"""
import os
import sys

import matplotlib.pyplot as plt

import fastcat as fc

out = sys.argv[1] if len(sys.argv) > 1 else "."

s = fc.calculate_spectrum(120, 12, 3, 60, monitor=None)
s.attenuate(0.4, fc.get_mu(z=13))

# --- Optical spread function of one detector --------------------------------
det = fc.Detector(s, "CsI-784-micrometer")
print(det)
fig, ax = plt.subplots(figsize=(4.5, 4))
im = det.get_plot(ax)
fig.colorbar(im, ax=ax, label="Relative signal")
fig.tight_layout()
fig.savefig(os.path.join(out, "detector_osf.png"), dpi=120)

# --- MTFs of several kV detectors --------------------------------------------
fig, ax = plt.subplots(figsize=(6, 4))
for name in ["CsI-784-micrometer", "CsI-392-micrometer", "CsI-150-micrometer",
             "CWO-784-micrometer"]:
    fc.Detector(s, name).get_plot_mtf_real(ax, label=name)
ax.set_xlim(0, 2.5)
ax.set_ylim(0, 1.05)
ax.set_title("MTF for a 120 kVp beam")
fig.tight_layout()
fig.savefig(os.path.join(out, "detector_mtf.png"), dpi=120)

# --- Focal spot blur ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 4))
for fs in [None, 0.6, 1.2]:
    det = fc.Detector(s, "CsI-392-micrometer")
    if fs is not None:
        det.add_focal_spot(fs)
    det.get_plot_mtf_real(ax, label="No focal spot" if fs is None else f"{fs} mm focal spot")
ax.set_xlim(0, 1.3)
ax.set_ylim(0, 1.05)
ax.set_title("CsI-392-micrometer with focal spot blur")
fig.tight_layout()
fig.savefig(os.path.join(out, "detector_focal_spot.png"), dpi=120)
print("Saved detector_osf.png, detector_mtf.png and detector_focal_spot.png")
