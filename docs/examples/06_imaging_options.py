"""
Imaging options on the Catphan 515 low-contrast module: dose and noise,
scatter and anti-scatter grid, and bowtie filters. The ray tracing is done
once and saved, so the later simulations reuse it.

Usage:  python 06_imaging_options.py [output_folder]
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

import fastcat as fc

out = sys.argv[1] if len(sys.argv) > 1 else "."

s = fc.calculate_spectrum(100, 14, 3, 50, monitor=None)
s.attenuate(0.4, fc.get_mu(z=13))
det = fc.Detector(s, "CsI-784-micrometer")

phantom = fc.Catphan_515()
angles = np.linspace(0, 2 * np.pi, 180, endpoint=False)

# Ray trace once (noise-free) and save the attenuation for every energy
phantom.return_projs(det, s, angles, mgy=0.0, save_proj=True,
                     proj_file="catphan515_kv")
reuse = dict(load_proj=True, proj_file="catphan515_kv")
phantom.reconstruct("FDK", filt="hamming")
noise_free = phantom.img[5].copy()

# --- 1. Dose and noise --------------------------------------------------------
# The noise is the difference from the noise-free reconstruction, measured
# in a uniform region at the centre of the phantom.
doses = [0.01, 0.1, 1.0]
fig, ax = plt.subplots(2, 3, figsize=(12, 8.2))
for col, mgy in enumerate(doses):
    phantom.return_projs(det, s, angles, mgy=mgy, **reuse)
    phantom.reconstruct("FDK", filt="hamming")
    img = phantom.img[5]
    noise = (img - noise_free)[236:276, 236:276].std()
    ax[0, col].imshow(img, cmap="gray", vmin=0.12, vmax=0.30)
    ax[0, col].set_title(f"{mgy} mGy per projection")
    ax[1, col].imshow(img - noise_free, cmap="gray", vmin=-0.05, vmax=0.05)
    ax[1, col].set_title(f"Noise: σ = {noise:.4f} /cm")
    print(f"{mgy} mGy -> noise {noise:.4f} 1/cm")
for a in ax.ravel():
    a.axis("off")
fig.tight_layout()
fig.savefig(os.path.join(out, "options_dose.png"), dpi=100)

# --- 2. Scatter and anti-scatter grid (noise-free projections) --------------
fig, ax = plt.subplots(figsize=(6, 3.8))
for label, opts in [("No scatter", dict(scat_on=False)),
                    ("Scatter", dict(scat_on=True)),
                    ("Scatter + anti-scatter grid", dict(scat_on=True, ASG=True))]:
    phantom.return_projs(det, s, angles, mgy=0.0, **opts, **reuse)
    ax.plot(phantom.proj[0, 32], label=label)
ax.set_xlabel("Detector column u")
ax.set_ylabel("-ln(I / I0)  (×10)")
ax.set_title("Projection profile through the phantom")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(out, "options_scatter.png"), dpi=120)

# --- 3. Bowtie filters: flood field reaching the detector ---------------------
fig, ax = plt.subplots(figsize=(6, 3.8))
for label, opts in [("No bowtie", dict()),
                    ("bowtie_asym", dict(bowtie=True, filter="bowtie_asym")),
                    ("bowtie_real", dict(bowtie=True, filter="bowtie_real"))]:
    phantom.return_projs(det, s, angles, mgy=0.0, **opts, **reuse)
    ax.plot(phantom.flood / phantom.flood.max(), label=label)
ax.set_xlabel("Detector column u")
ax.set_ylabel("Relative flood signal")
ax.set_title("Flood field with bowtie filters")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(out, "options_bowtie.png"), dpi=120)
print("Saved options_dose.png, options_scatter.png and options_bowtie.png")
