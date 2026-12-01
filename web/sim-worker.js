/*
 * Simulation worker: runs fastcat's Python code in Pyodide (WebAssembly).
 * This is a module worker; Pyodide 314 does not support classic workers.
 */
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.7/full/pyodide.mjs";
import "./kernels.js";

const PYODIDE_VERSION = "314.0.7";
const PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const PYDICOM_WHEEL = "pydicom-3.0.2-py3-none-any.whl"; // served next to this file
const DICOM_DIR = "/tmp/dicom";

let pyodide = null;
let web = null;
let pydicomLoaded = false;

function log(text) {
  self.postMessage({ type: "log", text: String(text) });
}

function bytesToBuffer(u8) {
  // Copy into a standalone, aligned ArrayBuffer
  return u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
}

async function init() {
  log("Loading Python (Pyodide " + PYODIDE_VERSION + ")…");
  pyodide = await loadPyodide({ indexURL: PYODIDE_URL });
  pyodide.setStdout({ batched: log });
  pyodide.setStderr({ batched: log });
  log("Loading numpy and scipy…");
  await pyodide.loadPackage(["numpy", "scipy"], { messageCallback: () => {} });
  log("Loading fastcat…");
  const response = await fetch("fastcat-bundle.zip");
  if (!response.ok) throw new Error("Could not download fastcat-bundle.zip");
  pyodide.unpackArchive(await response.arrayBuffer(), "zip", {
    extractDir: "/home/pyodide/fastcat_bundle",
  });
  pyodide.runPython("import sys; sys.path.insert(0, '/home/pyodide/fastcat_bundle')");
  web = pyodide.pyimport("fastcat_web");
  return JSON.parse(web.info());
}

function prepare(params) {
  const result = web.prepare(JSON.stringify(params));
  const r = result.toJs({ dict_converter: Object.fromEntries });
  result.destroy();
  const message = {
    type: "prepared",
    nz: r.nz, ny: r.ny, nx: r.nx, nGroups: r.n_groups, materials: r.materials,
    nAng: r.n_angles, nv: r.nv, nu: r.nu, vox: r.vox, accuracy: r.accuracy,
    groups: bytesToBuffer(r.groups),
    density: r.density ? bytesToBuffer(r.density) : null,
    src: bytesToBuffer(r.src), det0: bytesToBuffer(r.det0),
    eu: bytesToBuffer(r.eu), ev: bytesToBuffer(r.ev),
  };
  const transfer = [message.groups, message.src, message.det0, message.eu, message.ev];
  if (message.density) transfer.push(message.density);
  self.postMessage(message, transfer);
}

async function loadDicom(files) {
  // The files stay in this browser: they are written to Pyodide's in-memory
  // file system, read by fastcat (pydicom), then deleted.
  if (!pydicomLoaded) {
    log("Loading pydicom…");
    const response = await fetch(PYDICOM_WHEEL);
    if (!response.ok) throw new Error("Could not download " + PYDICOM_WHEEL);
    pyodide.unpackArchive(await response.arrayBuffer(), "wheel");
    pydicomLoaded = true;
  }
  const FS = pyodide.FS;
  FS.mkdirTree(DICOM_DIR);
  for (const name of FS.readdir(DICOM_DIR)) {
    if (name !== "." && name !== "..") FS.unlink(`${DICOM_DIR}/${name}`);
  }
  files.forEach((file, i) => FS.writeFile(`${DICOM_DIR}/${i}.dcm`, new Uint8Array(file)));
  log(`Reading ${files.length} files…`);
  let result;
  try {
    result = web.load_dicom(DICOM_DIR);
  } finally {
    for (const name of FS.readdir(DICOM_DIR)) {
      if (name !== "." && name !== "..") FS.unlink(`${DICOM_DIR}/${name}`);
    }
  }
  const r = result.toJs({ dict_converter: Object.fromEntries });
  result.destroy();
  const message = {
    type: "dicom_loaded", nz: r.nz, ny: r.ny, nx: r.nx, spacing: r.spacing,
    sagittal: bytesToBuffer(r.sagittal), axial: bytesToBuffer(r.axial),
  };
  self.postMessage(message, [message.sagittal, message.axial]);
}

function ctSlice(k) {
  const proxy = web.ct_slice(k);
  const bytes = proxy.toJs();
  proxy.destroy();
  const axial = bytesToBuffer(bytes);
  self.postMessage({ type: "ct_slice", k, axial }, [axial]);
}

function spectrum(params) {
  self.postMessage({ type: "spectrum", spectrum: JSON.parse(web.spectrum_info(JSON.stringify(params))) });
}

function simulate(params, integrals) {
  // integrals === null reuses the previous ray tracing
  const result = integrals
    ? web.simulate(JSON.stringify(params), integrals.map((buffer) => new Float32Array(buffer)))
    : web.simulate(JSON.stringify(params));
  const r = result.toJs({ dict_converter: Object.fromEntries });
  result.destroy();
  const message = {
    type: "result",
    projShape: r.proj_shape, reconShape: r.recon_shape, voxelMm: r.voxel_mm,
    projection: bytesToBuffer(r.projection),
    sinogram: bytesToBuffer(r.sinogram),
    recon: bytesToBuffer(r.recon),
    timing: JSON.parse(r.timing),
  };
  self.postMessage(message, [message.projection, message.sinogram, message.recon]);
}

const ready = init()
  .then((info) => self.postMessage({ type: "ready", info }))
  .catch((err) => self.postMessage({ type: "error", text: String(err && err.message || err) }));

self.onmessage = async (event) => {
  await ready;
  const m = event.data;
  try {
    if (m.cmd === "spectrum") spectrum(m.params);
    else if (m.cmd === "prepare") prepare(m.params);
    else if (m.cmd === "simulate") simulate(m.params, m.integrals);
    else if (m.cmd === "dicom") await loadDicom(m.files);
    else if (m.cmd === "ct_slice") ctSlice(m.k);
  } catch (err) {
    self.postMessage({ type: "error", text: String(err && err.message || err) });
  }
};
