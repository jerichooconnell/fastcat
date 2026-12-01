"""
Build the fastcat web app into a folder that any static web server
(for example GitHub Pages) can serve.

Usage:
    python web/build_site.py OUTPUT_FOLDER

The folder gets the HTML/JavaScript files and ``fastcat-bundle.zip``: the
fastcat Python package with a small subset of its data, precomputed kV
spectra and down-sampled phantoms. The browser loads the bundle into
Pyodide. Needs fastcat installed (it calculates the spectra and reads the
phantoms).
"""
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
sys.path.insert(0, str(ROOT))
import fastcat as fc  # noqa: E402

DATA = ROOT / "fastcat" / "data"
CACHE = WEB / ".cache"

STATIC = ["index.html", "app.css", "app.js", "sim-worker.js", "trace-worker.js", "kernels.js"]
MODULES = ["__init__.py", "spectrum.py", "detector.py", "phantoms.py", "simulate.py",
           "utils.py", "projectors.py", "ct.py"]
# pydicom (pure Python) reads uploaded CTs in the browser; it is not part of Pyodide
PYDICOM = "pydicom==3.0.2"
KVPS = list(range(60, 150, 10))
ANODE_ANGLE = 14
DETECTORS = [
    ("CsI-784-micrometer", "CsI flat panel", "kV"),
    ("CsI-784-micro_thin", "CsI flat panel, thin", "kV"),
    ("CWO-784-micrometer", "CdWO₄ flat panel", "kV"),
    ("CuGOS-784-micrometer", "Cu/GOS portal imager (EPID)", "MV"),
]
MV_SPECTRA = [
    ("W_spectrum_6", "6 MV, tungsten target"),
    ("Varian_truebeam", "Varian TrueBeam 6X"),
    ("Al_spectrum_6", "6 MV, aluminium target"),
    ("C_spectrum_6", "6 MV, carbon target"),
    ("W_spectrum_25", "2.5 MV, tungsten target"),
    ("Al_spectrum_25", "2.5 MV, aluminium target"),
    ("C_spectrum_25", "2.5 MV, carbon target"),
]
BOWTIES = [("bowtie_asym", "Asymmetric bowtie"), ("bowtie_real", "Bowtie"),
           ("bowtie", "Bowtie (wide)")]
FDK_FILTERS = ["hamming", "ram_lak", "shepp_logan", "cosine", "hann"]


def kv_spectrum(kvp):
    """kV spectrum points from fastcat's tungsten-anode model (cached)."""
    CACHE.mkdir(exist_ok=True)
    cached = CACHE / f"kv_{kvp}_{ANODE_ANGLE}.npz"
    if not cached.exists():
        s = fc.calculate_spectrum(kvp, ANODE_ANGLE, 3, 50, monitor=None)
        x, y = s.get_points()
        np.savez(cached, x=np.asarray(x, float), y=np.asarray(y, float))
    return cached


def pydicom_wheel():
    """The pydicom wheel from PyPI (cached)."""
    CACHE.mkdir(exist_ok=True)
    pattern = PYDICOM.replace("==", "-") + "-*.whl"
    found = sorted(CACHE.glob(pattern))
    if not found:
        subprocess.run([sys.executable, "-m", "pip", "download", PYDICOM, "--no-deps",
                        "--only-binary=:all:", "--dest", str(CACHE)], check=True)
        found = sorted(CACHE.glob(pattern))
    return found[0]


def phantom_npz(phantom, step):
    labels = phantom.phantom[:, ::step, ::step].astype(np.int8)
    return dict(
        labels=labels,
        phan_map=np.array(phantom.phan_map, dtype=str),
        DSD=float(phantom.geomet.DSD),
        DSO=float(phantom.geomet.DSO),
        sVoxel=np.asarray(phantom.geomet.sVoxel, dtype=float),
    )


def build_bundle(path):
    phantoms = [
        ("catphan404_256", "Catphan 404 sensitometry, 256 px", fc.Catphan_404, 4),
        ("catphan404_512", "Catphan 404 sensitometry, 512 px", fc.Catphan_404, 2),
        ("catphan515_256", "Catphan 515 low contrast, 256 px", fc.Catphan_515, 2),
    ]
    manifest = {
        "phantoms": [{"id": pid, "label": label} for pid, label, _, _ in phantoms]
        + [{"id": "cylinder", "label": "Water cylinder with bone, lung, fat and Al rods"}],
        "detectors": [{"id": d, "label": label, "beam": beam} for d, label, beam in DETECTORS],
        "kvps": KVPS,
        "anode_angle": ANODE_ANGLE,
        "mv_spectra": [{"id": i, "label": label} for i, label in MV_SPECTRA],
        "bowties": [{"id": i, "label": label} for i, label in BOWTIES],
        "fdk_filters": FDK_FILTERS,
    }
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for module in MODULES:
            z.write(ROOT / "fastcat" / module, f"fastcat/{module}")
        z.write(WEB / "fastcat_web.py", "fastcat_web.py")

        def add_data(rel):
            z.write(DATA / rel, f"fastcat/data/{rel}")

        for det, _, _ in DETECTORS:
            for f in sorted((DATA / "Detectors" / det).glob("*.npy")):
                add_data(f.relative_to(DATA).as_posix())
        for f in sorted((DATA / "mu").glob("*.csv")):
            add_data(f.relative_to(DATA).as_posix())
        for f in sorted((DATA / "MV_spectra").glob("*.txt")):
            add_data(f.relative_to(DATA).as_posix())
        for name in ("scatter_updated.npy", "scatter_bowtie.npy"):
            add_data(f"scatter/{name}")
        for name, _ in BOWTIES:
            add_data(f"filters/{name}.npy")
        add_data("fluence2dose/f2d.csv")
        add_data("ct/schneider_topas.txt")
        add_data("density.npy")

        for kvp in KVPS:
            z.write(kv_spectrum(kvp), f"web_data/spectra/kv_{kvp}.npz")
        for pid, _, cls, step in phantoms:
            buffer = CACHE / f"{pid}.npz"
            np.savez_compressed(buffer, **phantom_npz(cls(), step))
            z.write(buffer, f"web_data/phantoms/{pid}.npz")
        z.writestr("web_data/manifest.json", json.dumps(manifest, indent=1))


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in STATIC:
        shutil.copy2(WEB / name, out / name)
    wheel = pydicom_wheel()
    shutil.copy2(wheel, out / wheel.name)
    build_bundle(out / "fastcat-bundle.zip")
    size = (out / "fastcat-bundle.zip").stat().st_size / 1e6
    print(f"Built the fastcat web app in {out} (bundle {size:.1f} MB)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
