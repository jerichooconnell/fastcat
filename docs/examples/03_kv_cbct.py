"""
kV CBCT of the Catphan 404 sensitometry module: spectrum, detector,
projections and FDK reconstruction.

Usage:  python 03_kv_cbct.py [output_folder]
"""
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

import fastcat as fc

out = sys.argv[1] if len(sys.argv) > 1 else "."
start = time.time()

# 1. Spectrum: 100 kVp tungsten anode with aluminium and titanium filtration
s = fc.calculate_spectrum(100, 14, 3, 50, monitor=None)
s.attenuate(0.4, fc.get_mu(z=13))
s.attenuate(0.089, fc.get_mu(z=22))

# 2. Detector: 784 micrometer CsI flat panel with a 1.2 mm focal spot
det = fc.Detector(s, "CsI-784-micrometer")
det.add_focal_spot(1.2)

# 3. Phantom and scan: 180 projections over a full rotation
phantom = fc.Catphan_404()
angles = np.linspace(0, 2 * np.pi, 180, endpoint=False)
phantom.return_projs(det, s, angles, mgy=0.04, ASG=True, bowtie=True,
                     filter="bowtie_asym")
t_sim = time.time() - start

# 4. Reconstruction with two different FDK filters
phantom.reconstruct("FDK", filt="ram_lak")
ram_lak = phantom.img[5].copy()
phantom.reconstruct("FDK", filt="hamming")
hamming = phantom.img[5].copy()
print(f"Simulation {t_sim:.0f} s, total {time.time() - start:.0f} s "
      f"(backend: {fc.get_backend()})")

# --- Figures -----------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].imshow(phantom.proj[0], cmap="gray", aspect="auto")
ax[0].set_title("Projection at 0°")
ax[0].set_xlabel("Detector column u")
ax[0].set_ylabel("Detector row v")
ax[1].imshow(phantom.proj[:, 32, :], cmap="gray", aspect="auto")
ax[1].set_title("Sinogram (row 32)")
ax[1].set_xlabel("Detector column u")
ax[1].set_ylabel("Projection number")
fig.tight_layout()
fig.savefig(os.path.join(out, "kv_projections.png"), dpi=110)

window = dict(vmin=0.12, vmax=0.32, cmap="gray")
fig, ax = plt.subplots(1, 3, figsize=(13, 4.4))
ax[0].imshow(phantom.phantom[5], cmap="tab20", interpolation="nearest")
ax[0].set_title("Phantom material map")
ax[1].imshow(ram_lak, **window)
ax[1].set_title("FDK, ram_lak filter")
im = ax[2].imshow(hamming, **window)
ax[2].set_title("FDK, hamming filter")
for a in ax:
    a.axis("off")
fig.colorbar(im, ax=ax[1:], label="μ (1/cm)", shrink=0.85)
fig.savefig(os.path.join(out, "kv_reconstruction.png"), dpi=110, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(6, 3.5))
mm = (np.arange(hamming.shape[1]) - hamming.shape[1] / 2) * phantom.geomet.dVoxel[2]
ax.plot(mm, ram_lak[512], lw=0.6, label="ram_lak")
ax.plot(mm, hamming[512], lw=1.0, label="hamming")
ax.set_xlabel("Position (mm)")
ax.set_ylabel("μ (1/cm)")
ax.set_title("Central horizontal profile")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(out, "kv_profile.png"), dpi=110)
print("Saved kv_projections.png, kv_reconstruction.png and kv_profile.png")
