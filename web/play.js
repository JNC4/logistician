// The page: the board, the game, and Logistician in a worker (worker.js, engine.js).
//
// The engine is the referee: after every move the page asks it for the position (`status`)
// and the legal moves (`legal`), and draws what it says. The page itself only names moves
// (in algebraic notation) and moves pieces about.

// The network: one file, named by its version, so a copy the browser stored stays right.
const NET = {
  url: 'https://huggingface.co/jnc4/logistician/resolve/main/logistician-cea66511.nnue.gz',
  bytes: 66560832,
  gzBytes: 35154368,
  sha256: 'cea66511ab2a20bfd7ddd9348d20f77fb0a74e8997469e0978e731746cc8477c',
};
// Served locally, the page takes the copy in web/net/ (tools/fetch_net.sh --web).
if (['localhost', '127.0.0.1'].includes(location.hostname)) NET.url = 'net/logistician-cea66511.nnue.gz';
const HASH_MB = 64;

const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const FILES = 'abcdefgh';
const NAMES = { p: 'pawn', n: 'knight', b: 'bishop', r: 'rook', q: 'queen', k: 'king' };

const $ = (id) => document.getElementById(id);
const boardEl = $('board');
const statusEl = $('status');
const detailEl = $('detail');
const movesEl = $('moves');
const progressEl = $('progress');

// The game as the engine last described it.
const game = {
  human: 'w',
  moves: [], // UCI, from the start position
  sans: [], // the same in algebraic notation
  board: parseFen(START), // square name -> piece letter (upper case White)
  turn: 'w',
  legal: [],
  state: 'playing',
  check: false,
};
let flipped = false;
let selected = null; // the square of the piece picked up
let ready = false;
let busy = 0; // requests to the engine in flight
let thinking = false;
let generation = 0; // a new game or a take-back makes older answers stale
let promotion = null; // a pawn move waiting for its piece

// ---------------------------------------------------------------------------------------
// The engine
// ---------------------------------------------------------------------------------------

const waiting = []; // {prefix, resolve, onInfo}: answers come back in the order asked
let worker = null;

function ask(line, prefix, onInfo) {
  return new Promise((resolve) => {
    waiting.push({ prefix, resolve, onInfo });
    worker.postMessage({ line });
  });
}

function tell(line) {
  worker.postMessage({ line });
}

function startEngine() {
  if (!('WebAssembly' in self) || !('DecompressionStream' in self) || !('caches' in self)) {
    boardEl.innerHTML = '';
    say('This browser cannot run the engine: it needs WebAssembly, streams and a secure page.', true);
    return;
  }
  worker = new Worker('worker.js', { type: 'module' });
  worker.onmessage = ({ data }) => {
    if (data.progress) {
      const { loaded, total } = data.progress;
      progressEl.hidden = false;
      progressEl.value = loaded / total;
      say(`Fetching the network: ${mb(loaded)} of ${mb(total)} MB (once; your browser keeps it).`);
    } else if (data.ready) {
      progressEl.hidden = true;
      ready = true;
      newGame('w');
    } else if (data.error) {
      progressEl.hidden = true;
      say(`The engine could not start: ${data.error}.`, true);
    } else if (data.line !== undefined) {
      const head = waiting[0];
      if (!head) return;
      if (data.line.startsWith(head.prefix)) {
        waiting.shift();
        head.resolve(data.line);
      } else if (head.onInfo && data.line.startsWith('info depth')) {
        head.onInfo(data.line);
      }
    }
  };
  worker.onerror = (e) => say(`The engine stopped: ${e.message || 'an error in its worker'}.`, true);
  say('Fetching the engine.');
  worker.postMessage({ start: { wasm: 'logistician.wasm', net: NET, hashMb: HASH_MB } });
}

// Send the moves, then read back the position and the legal moves.
async function sync() {
  const asked = generation;
  busy++;
  tell(`position startpos moves ${game.moves.join(' ')}`.trim());
  const status = await ask('status', 'status ');
  const legal = await ask('legal', 'legal');
  busy--;
  if (asked !== generation) return false;
  // status <state> check <0|1> fen <FEN>
  const t = status.split(' ');
  game.state = t[1];
  game.check = t[3] === '1';
  const fen = t.slice(5).join(' ');
  game.board = parseFen(fen);
  game.turn = fen.split(' ')[1];
  game.legal = legal.split(' ').slice(1).filter(Boolean);
  return true;
}

// ---------------------------------------------------------------------------------------
// The game
// ---------------------------------------------------------------------------------------

async function newGame(side) {
  if (!ready) return;
  generation++;
  Object.assign(game, { human: side, moves: [], sans: [], state: 'playing', check: false });
  flipped = side === 'b';
  selected = null;
  promotion = null;
  detail('');
  tell('ucinewgame');
  if (!(await sync())) return;
  draw();
  if (game.turn !== game.human) think();
  else say('Your move: you play White.');
}

async function play(uci) {
  const san = toSan(game.board, game.legal, uci);
  game.moves.push(uci);
  selected = null;
  promotion = null;
  draw();
  if (!(await sync())) return;
  game.sans.push(san + mark());
  draw();
  if (!over()) think();
}

async function think() {
  const asked = generation;
  thinking = true;
  draw();
  say('Logistician is thinking.');
  let info = null;
  const best = await ask(`go movetime ${moveTime()}`, 'bestmove', (line) => {
    const parsed = parseInfo(line);
    if (parsed) {
      info = parsed;
      if (asked === generation) detail(describe(info, false));
    }
  });
  thinking = false;
  if (asked !== generation) return;
  const uci = best.split(' ')[1];
  const san = toSan(game.board, game.legal, uci);
  game.moves.push(uci);
  if (!(await sync())) return;
  game.sans.push(san + mark());
  draw();
  if (info) detail(describe(info, true));
  if (!over()) say(`Logistician played ${san}${mark()}. ${game.check ? 'Check. ' : ''}Your move.`);
}

// Back to the human's last move, before it.
async function takeBack() {
  if (!ready || busy || thinking) return;
  const last = lastHumanPly();
  if (last < 0) return;
  generation++;
  game.moves = game.moves.slice(0, last);
  game.sans = game.sans.slice(0, last);
  selected = null;
  promotion = null;
  detail('');
  if (!(await sync())) return;
  draw();
  say('Your move.');
}

function lastHumanPly() {
  for (let i = game.moves.length - 1; i >= 0; i--) {
    if ((i % 2 === 0 ? 'w' : 'b') === game.human) return i;
  }
  return -1;
}

function over() {
  const human = game.turn === game.human;
  const text = {
    checkmate: human ? 'Checkmate: Logistician wins.' : 'Checkmate: you win.',
    stalemate: 'Stalemate: a draw.',
    threefold: 'A draw: the same position for the third time.',
    fifty: 'A draw by the fifty-move rule.',
    material: 'A draw: neither side has enough left to mate.',
  }[game.state];
  if (text) say(text);
  return Boolean(text);
}

function mark() {
  return game.state === 'checkmate' ? '#' : game.check ? '+' : '';
}

function moveTime() {
  return Number(document.querySelector('input[name="time"]:checked').value);
}

// ---------------------------------------------------------------------------------------
// Algebraic notation, from the board and the legal moves before the move
// ---------------------------------------------------------------------------------------

function toSan(board, legal, uci) {
  const from = uci.slice(0, 2);
  const to = uci.slice(2, 4);
  const promo = uci[4];
  const piece = board[from];
  const type = piece.toLowerCase();
  if (type === 'k' && Math.abs(FILES.indexOf(from[0]) - FILES.indexOf(to[0])) === 2) {
    return to[0] === 'g' ? 'O-O' : 'O-O-O';
  }
  const capture = Boolean(board[to]) || (type === 'p' && from[0] !== to[0]);
  if (type === 'p') return (capture ? `${from[0]}x` : '') + to + (promo ? `=${promo.toUpperCase()}` : '');
  const rivals = legal
    .filter((m) => m.slice(2, 4) === to && m.slice(0, 2) !== from && board[m.slice(0, 2)] === piece)
    .map((m) => m.slice(0, 2));
  let which = '';
  if (rivals.length) {
    if (!rivals.some((s) => s[0] === from[0])) which = from[0];
    else if (!rivals.some((s) => s[1] === from[1])) which = from[1];
    else which = from;
  }
  return type.toUpperCase() + which + (capture ? 'x' : '') + to;
}

function parseFen(fen) {
  const board = {};
  fen.split(' ')[0].split('/').forEach((row, i) => {
    let f = 0;
    for (const c of row) {
      if (c >= '1' && c <= '8') f += Number(c);
      else board[FILES[f++] + (8 - i)] = c;
    }
  });
  return board;
}

// `info depth D ... score cp X|mate M ... nodes N nps R ...`, the score from the side to
// move, turned to White's view.
function parseInfo(line) {
  const t = line.split(' ');
  const at = (k) => t[t.indexOf(k) + 1];
  if (!t.includes('score')) return null;
  const kind = at('score');
  const value = Number(t[t.indexOf('score') + 2]);
  const sign = game.turn === 'w' ? 1 : -1;
  return { depth: Number(at('depth')), nodes: Number(at('nodes')), nps: Number(at('nps')), kind, value: sign * value };
}

function describe(info, done) {
  const n = (x) => x.toLocaleString('en-GB');
  const view =
    info.kind === 'mate'
      ? `it sees mate in ${Math.abs(info.value)} for ${info.value > 0 ? 'White' : 'Black'}`
      : info.value === 0
        ? 'it rates the position level'
        : `it rates White ${info.value > 0 ? '+' : '−'}${(Math.abs(info.value) / 100).toFixed(2)}`;
  return `${done ? 'It looked' : 'Looking'} ${info.depth} half-moves ahead, ${n(info.nodes)} positions at ${n(info.nps)} a second; ${view}.`;
}

// ---------------------------------------------------------------------------------------
// The board
// ---------------------------------------------------------------------------------------

const squares = {}; // name -> button
let focusName = 'e2';

function buildBoard() {
  boardEl.innerHTML = '';
  boardEl.setAttribute('role', 'group');
  for (let r = 0; r < 8; r++) {
    for (let f = 0; f < 8; f++) {
      const name = FILES[f] + (8 - r);
      const sq = document.createElement('button');
      sq.type = 'button';
      sq.className = (f + r) % 2 ? 'sq dark' : 'sq';
      sq.dataset.sq = name;
      sq.tabIndex = -1;
      squares[name] = sq;
    }
  }
  boardEl.addEventListener('pointerdown', onPointerDown);
  boardEl.addEventListener('click', (e) => {
    // Pointers are handled on down and up; a click with no pointer is the keyboard.
    if (e.detail !== 0) return;
    const sq = e.target.closest('.sq');
    if (sq) choose(sq.dataset.sq);
  });
  boardEl.addEventListener('keydown', onKey);
}

function order() {
  const names = [];
  for (let r = 0; r < 8; r++) for (let f = 0; f < 8; f++) names.push(FILES[f] + (8 - r));
  return flipped ? names.reverse() : names;
}

function draw() {
  const names = order();
  const last = game.moves.at(-1);
  const targets = selected ? game.legal.filter((m) => m.startsWith(selected)).map((m) => m.slice(2, 4)) : [];
  const canMove = ready && !busy && !thinking && game.state === 'playing' && game.turn === game.human;
  names.forEach((name, i) => {
    const sq = squares[name];
    if (boardEl.children[i] !== sq) boardEl.insertBefore(sq, boardEl.children[i] || null);
    const piece = game.board[name];
    sq.replaceChildren();
    if (piece) {
      const img = document.createElement('img');
      // Logistician's own king wears a gear for a crown.
      const kind = piece.toLowerCase() === 'k' && !isHumans(piece) ? 'L' : piece.toUpperCase();
      img.src = `pieces/${piece === piece.toUpperCase() ? 'w' : 'b'}${kind}.svg`;
      img.alt = '';
      img.draggable = false;
      sq.append(img);
    }
    if (i % 8 === 0) sq.append(label('rank', name[1]));
    if (i >= 56) sq.append(label('file', name[0]));
    sq.classList.toggle('last', Boolean(last) && (last.startsWith(name) || last.slice(2, 4) === name));
    sq.classList.toggle('sel', name === selected);
    sq.classList.toggle('to', targets.includes(name));
    sq.classList.toggle('take', targets.includes(name) && Boolean(piece));
    sq.classList.toggle('mine', canMove && Boolean(piece) && isHumans(piece));
    sq.tabIndex = name === focusName ? 0 : -1;
    const who = piece ? `${piece === piece.toUpperCase() ? 'white' : 'black'} ${NAMES[piece.toLowerCase()]}` : 'empty';
    sq.setAttribute('aria-label', `${name}, ${who}${name === selected ? ', picked up' : ''}`);
  });
  $('takeback').disabled = !ready || Boolean(busy) || thinking || lastHumanPly() < 0;
  $('new-white').disabled = $('new-black').disabled = !ready;
  $('flip').disabled = !ready;
  drawMoves();
}

function label(kind, text) {
  const s = document.createElement('span');
  s.className = kind;
  s.textContent = text;
  s.setAttribute('aria-hidden', 'true');
  return s;
}

function drawMoves() {
  const parts = [];
  game.sans.forEach((san, i) => parts.push(i % 2 === 0 ? `${i / 2 + 1}. ${san}` : san));
  movesEl.textContent = parts.join(' ');
}

function isHumans(piece) {
  return (piece === piece.toUpperCase()) === (game.human === 'w');
}

function canMoveNow() {
  return ready && !busy && !thinking && !promotion && game.state === 'playing' && game.turn === game.human;
}

// Pick up a piece of yours, or put the one picked up down here.
function choose(name) {
  if (!canMoveNow()) return;
  if (selected && tryMove(selected, name)) return;
  const piece = game.board[name];
  selected = piece && isHumans(piece) && selected !== name ? name : null;
  draw();
}

function tryMove(from, to) {
  const moves = game.legal.filter((m) => m.startsWith(from + to));
  if (!moves.length) return false;
  if (moves.length === 1) {
    play(moves[0]);
    return true;
  }
  askPromotion(moves);
  return true;
}

function askPromotion(moves) {
  promotion = moves;
  statusEl.replaceChildren('Promote to: ');
  for (const p of ['q', 'r', 'b', 'n']) {
    const m = moves.find((x) => x[4] === p);
    if (!m) continue;
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = NAMES[p][0].toUpperCase() + NAMES[p].slice(1);
    b.addEventListener('click', () => play(m));
    statusEl.append(b, ' ');
  }
  statusEl.querySelector('button')?.focus();
}

// Drag a piece, or press it and then press where it goes.
let drag = null;

function onPointerDown(e) {
  const sq = e.target.closest('.sq');
  if (!sq || e.button > 0) return;
  const name = sq.dataset.sq;
  focusName = name;
  if (!canMoveNow()) return;
  if (selected && selected !== name && tryMove(selected, name)) return;
  const piece = game.board[name];
  if (!piece || !isHumans(piece)) {
    selected = null;
    draw();
    return;
  }
  const wasSelected = selected === name;
  selected = name;
  draw();
  const rect = sq.getBoundingClientRect();
  const ghost = sq.querySelector('img').cloneNode();
  ghost.className = 'ghost';
  ghost.style.width = `${rect.width}px`;
  ghost.style.height = `${rect.height}px`;
  drag = { from: name, ghost, size: rect.width, moved: false, wasSelected };
  place(e);
  boardEl.setPointerCapture(e.pointerId);
  boardEl.addEventListener('pointermove', onPointerMove);
  boardEl.addEventListener('pointerup', onPointerUp);
  boardEl.addEventListener('pointercancel', onPointerUp);
}

function place(e) {
  drag.ghost.style.left = `${e.clientX - drag.size / 2}px`;
  drag.ghost.style.top = `${e.clientY - drag.size / 2}px`;
}

function onPointerMove(e) {
  if (!drag) return;
  if (!drag.moved) {
    drag.moved = true;
    document.body.append(drag.ghost);
    squares[drag.from].classList.add('lifted');
  }
  place(e);
}

function onPointerUp(e) {
  boardEl.removeEventListener('pointermove', onPointerMove);
  boardEl.removeEventListener('pointerup', onPointerUp);
  boardEl.removeEventListener('pointercancel', onPointerUp);
  if (!drag) return;
  const { from, ghost, moved, wasSelected } = drag;
  drag = null;
  ghost.remove();
  squares[from].classList.remove('lifted');
  const under = document.elementFromPoint(e.clientX, e.clientY)?.closest('.sq');
  const to = under && boardEl.contains(under) ? under.dataset.sq : null;
  if (e.type === 'pointerup' && to && to !== from && tryMove(from, to)) return;
  // Pressed and let go on the same square: a second press puts it back down.
  if (!moved && wasSelected) selected = null;
  else if (moved) selected = from;
  draw();
}

// The arrow keys move along the board; Enter or Space picks up and puts down.
function onKey(e) {
  const step = { ArrowUp: [0, 1], ArrowDown: [0, -1], ArrowLeft: [-1, 0], ArrowRight: [1, 0] }[e.key];
  if (!step) {
    if (e.key === 'Escape' && selected) {
      selected = null;
      draw();
    }
    return;
  }
  e.preventDefault();
  const sign = flipped ? -1 : 1;
  const f = Math.min(7, Math.max(0, FILES.indexOf(focusName[0]) + step[0] * sign));
  const r = Math.min(8, Math.max(1, Number(focusName[1]) + step[1] * sign));
  focusName = FILES[f] + r;
  draw();
  squares[focusName].focus();
}

// ---------------------------------------------------------------------------------------
// The words
// ---------------------------------------------------------------------------------------

function say(text, failed = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle('err', failed);
}

function detail(text) {
  detailEl.textContent = text;
}

function mb(bytes) {
  return (bytes / 1e6).toFixed(0);
}

$('new-white').addEventListener('click', () => newGame('w'));
$('new-black').addEventListener('click', () => newGame('b'));
$('takeback').addEventListener('click', takeBack);
$('flip').addEventListener('click', () => {
  flipped = !flipped;
  draw();
});

buildBoard();
draw();
startEngine();
