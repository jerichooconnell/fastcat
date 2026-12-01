/*
 * Ray-tracing worker. Receives the phantom once ("setup"), then computes the
 * per-material line integrals for chunks of projection angles ("trace").
 */
importScripts("kernels.js");

let setup = null;

self.onmessage = (event) => {
  const m = event.data;
  if (m.cmd === "setup") {
    setup = m;
    setup.groupsArray = new Uint8Array(m.groups);
    setup.densityArray = m.density ? new Float32Array(m.density) : null;
    return;
  }
  try {
    const out = self.fastcatKernels.traceGroups(
      setup.groupsArray, setup.nz, setup.ny, setup.nx, setup.nGroups,
      new Float64Array(m.src), new Float64Array(m.det0),
      new Float64Array(m.eu), new Float64Array(m.ev),
      m.nAng, setup.nv, setup.nu, setup.vox, setup.accuracy, setup.densityArray);
    self.postMessage({ out: out.buffer }, [out.buffer]);
  } catch (err) {
    self.postMessage({ error: String((err && err.stack) || err) });
  }
};
