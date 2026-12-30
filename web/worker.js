import createScanner from './oneshotscan.js';
import * as ort from './ort.wasm.min.mjs';

// Both runtimes share this dedicated worker. Single-threaded WASM works on
// static hosts without cross-origin isolation or a second inference worker.
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('./', import.meta.url).href;

async function load(model) {
  const response = await fetch(new URL(`${model}.bin`, import.meta.url));
  if (!response.ok) throw new Error(`Could not load ${model} (${response.status})`);
  const stream = response.body.pipeThrough(new DecompressionStream('gzip'));
  const bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  return ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
}

let active;

async function predict(model, data, dims, output) {
  const input = new ort.Tensor('float32', data, dims);
  const run = async session => {
    const result = await session.run({ [session.inputNames[0]]: input }, [output]);
    return result[output];
  };
  // Each mask is used once. A second mask can be requested between two
  // geometry passes, which should reuse the same UVDoc session.
  if (output === 'paper') {
    const mask = await load(model);
    try {
      return await run(mask);
    } finally {
      await mask.release();
    }
  }
  if (active?.model !== model) {
    await active?.session.release();
    active = { model, session: await load(model) };
  }
  return run(active.session);
}

async function scan(photo, longEdge) {
  const errors = [];
  const scanner = await createScanner({
    predict,
    preRun: [module => { module.ENV.OPENCV_IO_MAX_IMAGE_PIXELS = '16000000'; }],
    print(line) {
      const match = /^scan-progress:(\d+)$/.exec(line);
      if (match) postMessage({ progress: Number(match[1]) });
    },
    printErr: message => errors.push(message),
  });
  scanner.FS.writeFile('/photo', new Uint8Array(await photo.arrayBuffer()));
  const status = await scanner._scan(longEdge);
  if (status) throw new Error(errors.join('\n') || 'Scan failed');
  return {
    png: new Blob([scanner.FS.readFile('/scan.png')], { type: 'image/png' }),
    pdf: new Blob([scanner.FS.readFile('/scan.pdf')], { type: 'application/pdf' }),
  };
}

self.onmessage = async ({ data }) => {
  try {
    postMessage(await scan(data.photo, data.longEdge));
  } catch (error) {
    postMessage({ error: error.message || String(error) });
  }
};
