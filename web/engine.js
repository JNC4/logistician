// Logistician in WebAssembly: start it and talk to it in text (src/web.rs has the commands).
// Used by the page's worker (worker.js) and by tools/web_check.mjs.
//
//   const engine = await createEngine(wasmBytes, netBytes, hashMb, line => ...);
//   engine.command('position startpos moves e2e4');
//   engine.command('go movetime 2000');   // runs to the end; lines arrive as it searches

export async function createEngine(wasmBytes, netBytes, hashMb, onLine) {
  const decoder = new TextDecoder();
  const encoder = new TextEncoder();
  let memory = null;
  const env = {
    now_ms: () => performance.now(),
    // The view is made afresh on every call: memory.buffer changes when memory grows.
    emit: (ptr, len) => onLine(decoder.decode(new Uint8Array(memory.buffer, ptr >>> 0, len >>> 0))),
  };
  const { instance } = await WebAssembly.instantiate(wasmBytes, { env });
  const ex = instance.exports;
  memory = ex.memory;

  // Copy bytes into a buffer the engine allocates; the engine frees it.
  const put = (bytes) => {
    const ptr = ex.web_alloc(bytes.length) >>> 0;
    new Uint8Array(memory.buffer, ptr, bytes.length).set(bytes);
    return ptr;
  };

  if (ex.web_start(put(netBytes), netBytes.length, hashMb) !== 0) {
    throw new Error('the engine refused the net file');
  }
  return {
    command(line) {
      const bytes = encoder.encode(line);
      ex.web_command(put(bytes), bytes.length);
    },
  };
}
