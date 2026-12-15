// Check the browser build (web/) against the native engine, and the rules it referees.
//
// Its bench must search exactly as many nodes as the native engine built without tablebases
// (`cargo build --release --no-default-features`, then `bench`).
//
//   node tools/web_check.mjs <net-file> [expected-bench-nodes]
import { readFileSync } from 'node:fs';
import { createEngine } from '../web/engine.js';

const [netPath, expected] = process.argv.slice(2);
const wasm = readFileSync(new URL('../web/logistician.wasm', import.meta.url));
const net = new Uint8Array(readFileSync(netPath));
let lines = [];
const engine = await createEngine(wasm, net, 16, (line) => lines.push(line));
const run = (cmd) => { lines = []; engine.command(cmd); return lines; };

const bench = run('bench').find((l) => l.startsWith('bench '));
console.log(bench);
const nodes = Number(bench.split(' ')[2]);
let ok = true;
if (expected && nodes !== Number(expected)) {
  console.log(`FAIL: bench ${nodes}, native ${expected}`);
  ok = false;
}

// A few moves of self-play at 300 ms a move, with the rules' bookkeeping.
const moves = [];
run('ucinewgame');
for (let i = 0; i < 6; i++) {
  run(`position startpos moves ${moves.join(' ')}`);
  const legal = run('legal')[0].split(' ').slice(1);
  const out = run('go movetime 300');
  const best = out.at(-1).split(' ')[1];
  if (!legal.includes(best)) { console.log(`FAIL: bestmove ${best} not legal`); ok = false; break; }
  moves.push(best);
  console.log(`${best}  ${out.filter((l) => l.startsWith('info depth') && l.includes(' pv ')).at(-1)}`);
}
run(`position startpos moves ${moves.join(' ')}`);
console.log(run('status')[0]);
// The rules: fool's mate is checkmate, a bare-kings position is a draw.
run('position startpos moves f2f3 e7e5 g2g4 d8h4');
const mate = run('status')[0];
run('position fen 8/8/4k3/8/8/3K4/8/8 w - - 0 1');
const bare = run('status')[0];
console.log(mate); console.log(bare);
if (!mate.startsWith('status checkmate check 1') || !bare.startsWith('status material')) ok = false;
console.log(ok ? 'web check: PASS' : 'web check: FAIL');
process.exit(ok ? 0 : 1);
