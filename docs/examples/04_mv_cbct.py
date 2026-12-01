"""
MV CBCT of the Catphan 404 with a 6 MV tungsten-target beam and a
CuGOS electronic portal imaging device (EPID).

Usage:  python 04_mv_cbct.py [output_folder]
"""
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

import fastcat as fc

out = sys.argv[1] if len(sys.argv) > 1 else "."
start = time.time()

s = fc.Spectrum()
s.load("W_spectrum_6")  # 6 MV, tungsten target
det = fc.Detector(s, "CuGOS-784-micrometer")

phantom = fc.Catphan_404()
angles = np.linspace(0, 2 * np.pi, 90, endpoint=False)
phantom.return_projs(det, s, angles, mgy=0.4)
phantom.reconstruct("FDK", filt="hamming")
print(f"Total {time.time() - start:.0f} s (backend: {fc.get_backend()})")

img = phantom.img[5]
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
ax[0].imshow(phantom.proj[0], cmap="gray", aspect="auto")
ax[0].set_title("MV projection at 0°")
ax[0].set_xlabel("Detector column u")
ax[0].set_ylabel("Detector row v")
centre = img[400:624, 400:624]
im = ax[1].imshow(img, cmap="gray", vmin=np.percentile(centre, 0.5) - 0.02,
                  vmax=np.percentile(centre, 99.5) + 0.02)
ax[1].set_title("FDK reconstruction, 6 MV")
ax[1].axis("off")
fig.colorbar(im, ax=ax[1], label="μ (1/cm)", shrink=0.85)
fig.savefig(os.path.join(out, "mv_reconstruction.png"), dpi=110, bbox_inches="tight")
print("Saved mv_reconstruction.png")
