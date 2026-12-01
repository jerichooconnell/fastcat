"""
Glue between the fastcat web app and fastcat running in Pyodide.

The simulation itself is fastcat's own code. Two things differ from a
desktop run:

* Ray tracing is done once per material, in parallel JavaScript workers,
  instead of once per energy. Projection is linear in the attenuation map,
  so for each energy fastcat's attenuation map is projected exactly by
  combining the per-material line integrals with the attenuation
  coefficients fastcat assigned (see ``_ray_trace_from_groups``).
* fastcat's CPU projector kernels are replaced by JavaScript ports of the
  same algorithms (used by FDK and CGLS), because numba is not available
  in the browser.

This module also runs natively (without Pyodide), which the tests use to
check the browser results against.
"""

import json
import os
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore", message="Unable to import matplotlib")
import fastcat as fc  # noqa: E402
from fastcat import projectors  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WEB_DATA = os.path.join(HERE, "web_data")
DETECTOR_PITCH = 0.784  # mm; the web app uses the 784 micrometre detectors
CT_MAX_SIZE = 256       # uploaded CTs are averaged down to at most 256 x 256
CT_MAX_COLUMNS = 1024   # widest detector offered for CT phantoms

try:  # Inside Pyodide: use the JavaScript kernels for the CPU backend
    import js

    def _forward_js(vol, src, det0, e_u, e_v, vox, accuracy, out):
        js.fastcatKernels.forwardPy(vol, src, det0, e_u, e_v, vox, float(accuracy), out)

    def _backproject_js(proj, xs, ys, zs, off_o, cosa, sina, dso, dsd, cor, off_d,
                        dv, du, wscale, obliquity, out):
        js.fastcatKernels.backprojectPy(proj, xs, ys, zs, off_o, cosa, sina, dso, dsd,
                                        cor, off_d, float(dv), float(du), wscale,
                                        bool(obliquity), out)

    projectors._forward_numpy = _forward_js
    projectors._backproject_numpy = _backproject_js
    projectors._cpu_announced = True
    IN_BROWSER = True
except ImportError:
    IN_BROWSER = False

_state = {}


def _manifest():
    with open(os.path.join(WEB_DATA, "manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def info():
    """Versions and the options the web app can offer, as JSON."""
    import scipy

    return json.dumps({
        "fastcat": fc.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "manifest": _manifest(),
    })


# --- Building blocks --------------------------------------------------------
def make_spectrum(p):
    if p["beam"] == "kV":
        data = np.load(os.path.join(WEB_DATA, "spectra", f"kv_{int(p['kvp'])}.npz"))
        s = fc.Spectrum()
        s.x = data["x"].astype(float)
        s.y = data["y"].astype(float)
        s.kvp = int(p["kvp"])
        for z, key in ((13, "al_mm"), (29, "cu_mm"), (22, "ti_mm")):
            thickness = float(p.get(key, 0) or 0)
            if thickness > 0:
                s.attenuate(thickness / 10, fc.get_mu(z=z))
    else:
        s = fc.Spectrum()
        s.load(p["mv_spectrum"])
    return s


def spectrum_summary(s, beam):
    x, y = (np.asarray(v, dtype=float) for v in s.get_points())
    summary = {"x": x.tolist(), "y": (y / y.max()).tolist(),
               "mean_keV": float(np.sum(x * y) / np.sum(y))}
    if beam == "kV":
        summary["hvl_mm_al"] = 10 * float(s.hvl(0.5, mu=fc.get_mu(z=13)))
    return summary


def cylinder_phantom(n=256, nz=10):
    """Water cylinder with bone, lung, adipose and aluminium rods."""
    fov, dz = 200.0, 16.0
    xy = (np.arange(n) - (n - 1) / 2) * fov / n
    Y, X = np.meshgrid(xy, xy, indexing="ij")
    labels = np.zeros((nz, n, n), dtype=np.int8)
    labels[:, X**2 + Y**2 <= 90**2] = 1
    for label, angle in zip([2, 3, 4], [90, 210, 330]):
        cx, cy = 50 * np.cos(np.radians(angle)), 50 * np.sin(np.radians(angle))
        labels[:, (X - cx) ** 2 + (Y - cy) ** 2 <= 12**2] = label
    labels[:, X**2 + Y**2 <= 4**2] = 5
    phan_map = ["air", "water", "G4_BONE_CORTICAL_ICRP", "G4_LUNG_LD_ICRP",
                "G4_ADIPOSE_TISSUE_ICRP", "13"]
    geometry = {"DSD": 1500.0, "DSO": 1000.0, "sVoxel": [nz * dz, fov, fov]}
    return labels, phan_map, geometry


def load_dicom(folder):
    """Read an uploaded CT series; keep it for make_phantom and return a summary."""
    hu, spacing = fc.read_dicom(folder, max_size=CT_MAX_SIZE)
    _state["ct"] = {"hu": hu.astype(np.float32), "spacing": spacing}
    nz, ny, nx = hu.shape
    sagittal = np.ascontiguousarray(hu[:, :, nx // 2], dtype=np.float32)
    return {"nz": nz, "ny": ny, "nx": nx, "spacing": [float(v) for v in spacing],
            "sagittal": sagittal.tobytes(), "axial": ct_slice(nz // 2)}


def ct_slice(k):
    """One axial slice of the uploaded CT (HU, float32 bytes)."""
    hu = _state["ct"]["hu"]
    k = int(np.clip(k, 0, hu.shape[0] - 1))
    return np.ascontiguousarray(hu[k], dtype=np.float32).tobytes()


def ct_phantom(p):
    """
    A CT phantom from the uploaded scan: the slices the cone reaches around
    the chosen centre slice, which is placed at the isocentre.
    """
    if "ct" not in _state:
        raise ValueError("Choose your CT's DICOM files first")
    hu, spacing = _state["ct"]["hu"], _state["ct"]["spacing"]
    nz = hu.shape[0]
    centre = int(np.clip(int(p.get("ct_center", nz // 2)), 0, nz - 1))
    radius = 0.5 * max(hu.shape[1] * spacing[1], hu.shape[2] * spacing[2])
    dsd, dso = 1500.0, 1000.0
    half = 0.5 * int(p["rows"]) * DETECTOR_PITCH * (dso + radius) / dsd + spacing[0]
    n_half = int(np.ceil(half / spacing[0]))
    slab = np.full((2 * n_half + 1,) + hu.shape[1:], -1000.0, dtype=np.float32)
    lo, hi = centre - n_half, centre + n_half + 1
    slab[max(0, -lo):slab.shape[0] - max(0, hi - nz)] = hu[max(0, lo):min(nz, hi)]
    phantom = fc.CTPhantom(slab, spacing, n_rows=int(p["rows"]), pitch=DETECTOR_PITCH,
                           DSD=dsd, DSO=dso)
    geo = phantom.geomet
    if geo.nDetector[1] > CT_MAX_COLUMNS:
        print(f"The CT is wider than the detector; using {CT_MAX_COLUMNS} columns (truncated)")
        geo.nDetector = np.array([geo.nDetector[0], CT_MAX_COLUMNS])
        geo.sDetector = geo.nDetector * geo.dDetector
    geo.accuracy = float(p.get("accuracy", 0.5))
    return phantom


def make_phantom(p):
    name = p["phantom"]
    if name == "dicom":
        return ct_phantom(p)
    if name == "cylinder":
        labels, phan_map, geometry = cylinder_phantom()
    else:
        data = np.load(os.path.join(WEB_DATA, "phantoms", f"{name}.npz"))
        labels = data["labels"]
        phan_map = [str(m) for m in data["phan_map"]]
        geometry = {"DSD": float(data["DSD"]), "DSO": float(data["DSO"]),
                    "sVoxel": data["sVoxel"].astype(float).tolist()}
    if labels.max() >= len(phan_map):
        raise ValueError("Phantom labels exceed its material list")

    phantom = fc.Phantom()
    phantom.phantom = labels
    phantom.phan_map = phan_map
    phantom.is_non_integer = False
    geo = fc.geometry_default(nVoxel=labels.shape)
    geo.DSD, geo.DSO = geometry["DSD"], geometry["DSO"]
    geo.sVoxel = np.array(geometry["sVoxel"], dtype=float)
    geo.dVoxel = geo.sVoxel / geo.nVoxel
    geo.nDetector = np.array([int(p["rows"]), 512])
    geo.dDetector = np.array([DETECTOR_PITCH, DETECTOR_PITCH])
    geo.sDetector = geo.nDetector * geo.dDetector
    geo.accuracy = float(p.get("accuracy", 0.5))
    phantom.geomet = geo
    return phantom


def recon_geometry(geo, n_slices=8):
    """
    Reconstruction grid: a slab of thin slices inside the detector's cone.

    With few detector rows the cone covers only a few mm at the isocentre,
    while the phantoms' slices are 16 mm thick; slices whose centres fall
    outside the cone reconstruct to zero. The slab stays inside the cone
    even at the edge of the field of view nearest the source.
    """
    r = geo.copy()
    nv, dv = int(geo.nDetector[0]), float(geo.dDetector[0])
    radius = 0.5 * float(max(geo.sVoxel[1], geo.sVoxel[2]))
    half = 0.5 * nv * dv * (float(geo.DSO) - radius) / float(geo.DSD)
    thickness = 2 * 0.9 * half
    r.nVoxel = np.array([n_slices, geo.nVoxel[1], geo.nVoxel[2]])
    r.sVoxel = np.array([thickness, geo.sVoxel[1], geo.sVoxel[2]], dtype=float)
    r.dVoxel = r.sVoxel / r.nVoxel
    return r


def material_groups(phantom):
    """Map labels to groups of identical material (group 0 = empty)."""
    labels = phantom.phantom.astype(np.int64)
    present = [int(v) for v in np.unique(labels) if v > 0]
    materials = []
    lut = np.zeros(len(phantom.phan_map), dtype=np.uint8)
    for label in present:
        name = phantom.phan_map[label]
        if name not in materials:
            materials.append(name)
        lut[label] = materials.index(name) + 1
    return lut[labels], materials


# --- Steps called by the web app --------------------------------------------
def spectrum_info(params_json):
    """The beam spectrum (normalised) with its mean energy and HVL, as JSON."""
    p = json.loads(params_json)
    return json.dumps(spectrum_summary(make_spectrum(p), p["beam"]))


def prepare(params_json):
    """Build the phantom and geometry; return what the ray tracers need."""
    p = json.loads(params_json)
    phantom = make_phantom(p)
    angles = np.linspace(0, 2 * np.pi, int(p["n_angles"]), endpoint=False)
    groups, materials = material_groups(phantom)
    g = projectors._CpuGeometry(phantom.geomet, angles)
    src, det0, e_u, e_v, vox = g.ray_geometry()
    density = getattr(phantom, "density", None)
    ct = _state.get("ct")
    _state.clear()
    if ct is not None:
        _state["ct"] = ct
    _state.update(phantom=phantom, angles=angles, groups=groups, materials=materials,
                  density=density)
    nz, ny, nx = groups.shape
    return {
        "groups": groups.tobytes(),
        "density": None if density is None else np.ascontiguousarray(density, np.float32).tobytes(),
        "nz": nz, "ny": ny, "nx": nx,
        "n_groups": len(materials), "materials": materials,
        "src": src.tobytes(), "det0": det0.tobytes(), "eu": e_u.tobytes(),
        "ev": e_v.tobytes(), "vox": [float(v) for v in vox], "accuracy": g.accuracy,
        "n_angles": int(g.nang), "nv": int(g.ndet[0]), "nu": int(g.ndet[1]),
    }


def trace_groups_native():
    """Per-material line integrals with fastcat's own projector (for tests)."""
    phantom, groups, density = _state["phantom"], _state["groups"], _state["density"]
    weight = 1.0 if density is None else density
    return [
        projectors.forward_project(((groups == k + 1) * weight).astype(np.float32),
                                   phantom.geomet, _state["angles"], backend="cpu")
        for k in range(len(_state["materials"]))
    ]


def _as_array(buf, shape):
    if hasattr(buf, "to_memoryview"):  # JavaScript typed array (Pyodide)
        return np.frombuffer(buf.to_memoryview(), dtype=np.float32).reshape(shape)
    return np.asarray(buf, dtype=np.float32).reshape(shape)


def _ray_trace_from_groups(line_integrals, groups, density=None):
    flat_groups = groups.ravel()
    flat_density = None if density is None else np.asarray(density, np.float32).ravel()
    representative = []
    for k in range(len(line_integrals)):
        candidates = flat_groups == k + 1
        if flat_density is not None:
            candidates &= flat_density > 0
        hits = np.flatnonzero(candidates)
        representative.append(int(hits[0]) if hits.size else -1)

    def ray_trace(mu_map, tile=True):
        # mu_map is fastcat's attenuation map at the current energy. Every
        # voxel of a group has the same coefficient (mass attenuation
        # coefficient times density, for CT phantoms); the line integrals
        # were traced with the same density weighting.
        flat = mu_map.ravel()
        att = np.zeros(line_integrals[0].shape, dtype=np.float32)
        for integral, index in zip(line_integrals, representative):
            if index < 0:
                continue
            mu = float(flat[index])
            if flat_density is not None:
                mu /= float(flat_density[index])
            if mu != 0.0:
                att += np.float32(mu) * integral
        return att

    return ray_trace


def simulate(params_json, line_integrals=None):
    """
    Run fastcat's simulation and FDK reconstruction.

    ``line_integrals`` holds one array per material group from the ray
    tracers. Pass None to reuse the previous ones (same phantom and scan).
    """
    p = json.loads(params_json)
    phantom, angles = _state["phantom"], _state["angles"]
    nv, nu = (int(n) for n in phantom.geomet.nDetector)
    shape = (len(angles), nv, nu)
    if line_integrals is None or type(line_integrals).__name__ == "JsNull":
        integrals = _state["integrals"]
    else:
        integrals = [_as_array(b, shape) for b in line_integrals]
        _state["integrals"] = integrals
    phantom.ray_trace = _ray_trace_from_groups(integrals, _state["groups"], _state.get("density"))

    t0 = time.time()
    s = make_spectrum(p)
    det = fc.Detector(s, p["detector"])
    if float(p.get("focal_spot", 0) or 0) > 0:
        det.add_focal_spot(float(p["focal_spot"]))
    options = dict(mgy=float(p["mgy"]), scat_on=bool(p["scatter"]), ASG=bool(p["asg"]))
    if p.get("bowtie") and p["bowtie"] != "none":
        options.update(bowtie=True, filter=p["bowtie"])
    if p.get("seed") is not None:
        np.random.seed(int(p["seed"]))
    phantom.return_projs(det, s, angles, **options)
    t1 = time.time()
    rgeo = recon_geometry(phantom.geomet)
    phantom.img = projectors.fdk(phantom.proj, rgeo, angles, filter=p["filter"])
    t2 = time.time()

    proj = phantom.proj.astype(np.float32)
    img = phantom.img.astype(np.float32)
    return {
        "proj_shape": list(proj.shape),
        "projection": proj[0].tobytes(),
        "sinogram": np.ascontiguousarray(proj[:, nv // 2, :]).tobytes(),
        "recon": img.tobytes(),
        "recon_shape": list(img.shape),
        "voxel_mm": [float(v) for v in rgeo.dVoxel],
        "timing": json.dumps({"simulate_s": t1 - t0, "reconstruct_s": t2 - t1}),
    }
