// The engine's thread. The page sends {start: {wasm, net}} once, then {line} commands; it
// gets back {progress: {loaded, total}}, {ready: true}, {line} for every line the engine
// prints, and {error} if the engine cannot start. A search blocks this thread, not the
// page's.
import { createEngine } from './engine.js';

let engine = null;

onmessage = async (event) => {
  const { start, line } = event.data;
  if (start) {
    try {
      const [wasm, net] = await Promise.all([fetchBytes(start.wasm), fetchNet(start.net)]);
      engine = await createEngine(wasm, net, start.hashMb, (out) => postMessage({ line: out }));
      postMessage({ ready: true });
    } catch (err) {
      postMessage({ error: String((err && err.message) || err) });
    }
  } else if (line !== undefined && engine) {
    engine.command(line);
  }
};

async function fetchBytes(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
}

// The net: from the browser's cache when an earlier visit stored it, else downloaded with
// progress (gunzipped on the way when its name ends in .gz), checked against its SHA-256,
// and stored for the next visit. The URL names the net's version, so a stored copy never
// goes stale.
async function fetchNet({ url, bytes, gzBytes, sha256 }) {
  const cache = await caches.open('logistician-net').catch(() => null);
  const stored = cache && (await cache.match(url).catch(() => null));
  if (stored) {
    const data = new Uint8Array(await stored.arrayBuffer());
    if (data.length === bytes && (await hex(data)) === sha256) return data;
    await cache.delete(url);
  }

  const response = await fetch(url);
  if (!response.ok || !response.body) throw new Error(`the net: ${response.status}`);
  const total = url.endsWith('.gz') ? gzBytes : bytes;
  let loaded = 0;
  let last = 0;
  const counted = response.body.pipeThrough(
    new TransformStream({
      transform(chunk, controller) {
        loaded += chunk.length;
        if (loaded - last > 1 << 20 || loaded >= total) {
          last = loaded;
          postMessage({ progress: { loaded, total } });
        }
        controller.enqueue(chunk);
      },
    }),
  );
  const plain = url.endsWith('.gz') ? counted.pipeThrough(new DecompressionStream('gzip')) : counted;
  const data = new Uint8Array(await new Response(plain).arrayBuffer());
  if (data.length !== bytes || (await hex(data)) !== sha256) {
    throw new Error('the net arrived damaged (its size or SHA-256 is wrong)');
  }
  if (cache) await cache.put(url, new Response(data)).catch(() => {});
  return data;
}

async function hex(data) {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
  return Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('');
}
