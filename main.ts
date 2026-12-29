// rubiks-bot — an original two-phase 3x3x3 Rubik's Cube solver, written from scratch.
//
// Strategy (Kociemba-style two-phase, implemented independently):
//   Phase 1 drives the cube into the subgroup G1 (all edges oriented, all corners
//   oriented, the four middle-slice edges inside the middle slice) using the
//   coordinates flip (2^11), twist (3^7) and slice (C(12,4)), guided by two
//   pruning tables built at runtime by breadth-first search.
//   Phase 2 solves inside G1 with the ten moves U,U2,U',D,D2,D',R2,F2,L2,B2,
//   using the coordinates corner permutation (8!), UD-edge permutation (8!) and
//   middle-slice permutation (4!), guided by single- and joint-coordinate
//   pruning tables, also built at runtime.
//   Several phase-1 solutions are collected and each is finished in phase 2;
//   the shortest total wins. All search budgets are counted in nodes, never in
//   wall-clock time, so two runs produce byte-identical output.
//
// The cube definition (the six quarter turns and the facelet layout) follows the
// puzzle itself, as documented by the kit's generator/subject/cube.mjs header.
// Nothing here is copied from the kit's baseline solver.
//
// Usage: node main.ts — reads /input/<id>/cube.txt (or $MAKEFUN_INPUT_DIR) and
// writes /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR). Node 22+, stdlib only.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Tunable search budgets (node counts — deterministic, no clock anywhere).
// ---------------------------------------------------------------------------
const P1_MAX_SOLUTIONS = 400;    // phase-1 solutions collected per cube
const P1_NODE_CAP = 3000000;     // nodes for phase-1 collection, per cube
const P2_MAX_CANDIDATES = 20;    // phase-2 probe attempts per cube (best estimates first)
const P2_PROBE_CAP = 250000;     // nodes per phase-2 probe (easy candidates solve far below this)
const P2_DEEP_CAP = 1000000;     // nodes per phase-2 deep attempt
const CUBE_NODE_CAP = 10000000;  // total nodes per cube, all phases
const EARLY_EXIT_LEN = 16;       // stop improving once this short
const P2_MAX_DEPTH = 18;         // phase-2 never searches deeper than this

// ---------------------------------------------------------------------------
// Cube definition: the six quarter turns.
// Faces are U,R,F,D,L,B (0..5). A move is face*3 + power (0 cw, 1 half, 2 ccw).
// For a turn, cp[to] is the corner position the corner at `to` comes from and
// co[to] the orientation twist added there; ep/eo are the edge analogues.
// Applying a move M to a state S: newCp[to] = S.cp[M.cp[to]],
// newCo[to] = (S.co[M.cp[to]] + M.co[to]) % 3 (edges: same, mod 2).
// ---------------------------------------------------------------------------
const FACES = 'URFDLB';
const QCP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7], // U
  [4, 1, 2, 0, 7, 5, 6, 3], // R
  [1, 5, 2, 3, 0, 4, 6, 7], // F
  [0, 1, 2, 3, 5, 6, 7, 4], // D
  [0, 2, 6, 3, 4, 1, 5, 7], // L
  [0, 1, 3, 7, 4, 5, 2, 6], // B
];
const QCO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const QEP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], // U
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], // R
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], // F
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], // D
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], // L
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], // B
];
const QEO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

// Compose move A followed by move B (arrays of length 8 / 12).
function composeCp(a: number[], b: number[]): number[] {
  const o = new Array(8);
  for (let i = 0; i < 8; i++) o[i] = a[b[i]];
  return o;
}
function composeCo(a: number[], b: number[], bcp: number[]): number[] {
  const o = new Array(8);
  for (let i = 0; i < 8; i++) o[i] = (a[bcp[i]] + b[i]) % 3;
  return o;
}
function composeEp(a: number[], b: number[]): number[] {
  const o = new Array(12);
  for (let i = 0; i < 12; i++) o[i] = a[b[i]];
  return o;
}
function composeEo(a: number[], b: number[], bep: number[]): number[] {
  const o = new Array(12);
  for (let i = 0; i < 12; i++) o[i] = (a[bep[i]] + b[i]) % 2;
  return o;
}

// The 18 moves as flat tables.
const CPM = new Int8Array(18 * 8);
const COM = new Int8Array(18 * 8);
const EPM = new Int8Array(18 * 12);
const EOM = new Int8Array(18 * 12);
for (let f = 0; f < 6; f++) {
  let cp = QCP[f];
  let co = QCO[f];
  let ep = QEP[f];
  let eo = QEO[f];
  for (let p = 0; p < 3; p++) {
    const m = f * 3 + p;
    for (let i = 0; i < 8; i++) { CPM[m * 8 + i] = cp[i]; COM[m * 8 + i] = co[i]; }
    for (let i = 0; i < 12; i++) { EPM[m * 12 + i] = ep[i]; EOM[m * 12 + i] = eo[i]; }
    cp = composeCp(cp, QCP[f]);
    co = composeCo(co, QCO[f], QCP[f]);
    ep = composeEp(ep, QEP[f]);
    eo = composeEo(eo, QEO[f], QEP[f]);
  }
}

const MOVE_NAMES: string[] = [];
for (let f = 0; f < 6; f++) for (let p = 0; p < 3; p++) MOVE_NAMES.push(FACES[f] + ['', '2', "'"][p]);
const oppFace = (f: number): number => (f + 3) % 6;

// ---------------------------------------------------------------------------
// Facelet parsing. The 54-letter string is Kociemba order, faces U,R,F,D,L,B.
// Corner facelet triples and edge facelet pairs, from the net in the kit docs.
// ---------------------------------------------------------------------------
const CORNER_FACELET: number[][] = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET: number[][] = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

interface Cubie { cp: number[]; co: number[]; ep: number[]; eo: number[]; }

function fromFacelets(s: string): Cubie | null {
  if (!/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c: Cubie = {
    cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
  const seenC = new Set<number>();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  const seenE = new Set<number>();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) {
      j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
      o = 1;
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j;
    c.eo[i] = o;
  }
  return c;
}

// Apply one move (18-move numbering) to a cubie, in place on fresh arrays.
function applyMove(c: Cubie, m: number): Cubie {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  const o = m * 8;
  const p = m * 12;
  for (let to = 0; to < 8; to++) { cp[to] = c.cp[CPM[o + to]]; co[to] = (c.co[CPM[o + to]] + COM[o + to]) % 3; }
  for (let to = 0; to < 12; to++) { ep[to] = c.ep[EPM[p + to]]; eo[to] = (c.eo[EPM[p + to]] + EOM[p + to]) % 2; }
  return { cp, co, ep, eo };
}

// ---------------------------------------------------------------------------
// Coordinates: factorials, binomials, ranks.
// ---------------------------------------------------------------------------
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const BINOM: number[][] = [];
for (let n = 0; n <= 12; n++) {
  BINOM.push(new Array(13).fill(0));
  BINOM[n][0] = 1;
  for (let k = 1; k <= n; k++) BINOM[n][k] = BINOM[n - 1][k - 1] + BINOM[n - 1][k];
}
const Cnk = (n: number, k: number): number => (k < 0 || k > n || n < 0 ? 0 : BINOM[n][k]);

function permRank(a: number[]): number {
  let r = 0;
  const n = a.length;
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (a[j] < a[i]) smaller++;
    r += smaller * FACT[n - 1 - i];
  }
  return r;
}
function permUnrank(rank: number, n: number): number[] {
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const out = new Array(n);
  let r = rank;
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const idx = (r / f) | 0;
    r -= idx * f;
    out[i] = avail.splice(idx, 1)[0];
  }
  return out;
}
// Combination rank of 4 positions (ascending) among 12: sum C[p_k][k+1].
function combRank4(pos: number[]): number {
  return Cnk(pos[0], 1) + Cnk(pos[1], 2) + Cnk(pos[2], 3) + Cnk(pos[3], 4);
}
function combUnrank4(rank: number): number[] {
  const out = new Array(4);
  let r = rank;
  for (let k = 3; k >= 0; k--) {
    const hi = k === 3 ? 11 : out[k + 1] - 1;
    let p = hi;
    while (Cnk(p, k + 1) > r) p--;
    out[k] = p;
    r -= Cnk(p, k + 1);
  }
  return out;
}

const flipOf = (eo: number[]): number => {
  let f = 0;
  for (let i = 0; i < 11; i++) f |= eo[i] << i;
  return f;
};
const twistOf = (co: number[]): number => {
  let t = 0;
  for (let i = 6; i >= 0; i--) t = t * 3 + co[i];
  return t;
};
const sliceOf = (ep: number[]): number => {
  const pos: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  return combRank4(pos);
};
const SLICE_SOLVED = 494; // positions {8,9,10,11}

// ---------------------------------------------------------------------------
// Coordinate move tables, built at runtime from representatives.
// ---------------------------------------------------------------------------
function buildFlipMove(): Uint16Array {
  const tab = new Uint16Array(2048 * 18);
  const eo = new Array(12);
  const ne = new Array(12);
  for (let f = 0; f < 2048; f++) {
    let parity = 0;
    for (let i = 0; i < 11; i++) { eo[i] = (f >> i) & 1; parity ^= eo[i]; }
    eo[11] = parity;
    for (let m = 0; m < 18; m++) {
      const p = m * 12;
      for (let to = 0; to < 12; to++) ne[to] = (eo[EPM[p + to]] + EOM[p + to]) & 1;
      let nf = 0;
      for (let i = 0; i < 11; i++) nf |= ne[i] << i;
      tab[f * 18 + m] = nf;
    }
  }
  return tab;
}
function buildTwistMove(): Uint16Array {
  const tab = new Uint16Array(2187 * 18);
  const co = new Array(8);
  const nc = new Array(8);
  for (let t = 0; t < 2187; t++) {
    let r = t;
    let sum = 0;
    for (let i = 0; i < 7; i++) { co[i] = r % 3; sum += co[i]; r = (r / 3) | 0; }
    co[7] = (3 - (sum % 3)) % 3;
    for (let m = 0; m < 18; m++) {
      const o = m * 8;
      for (let to = 0; to < 8; to++) nc[to] = (co[CPM[o + to]] + COM[o + to]) % 3;
      let nt = 0;
      for (let i = 6; i >= 0; i--) nt = nt * 3 + nc[i];
      tab[t * 18 + m] = nt;
    }
  }
  return tab;
}
function buildSliceMove(): Uint16Array {
  const tab = new Uint16Array(495 * 18);
  const ep = new Array(12);
  const ne = new Array(12);
  for (let s = 0; s < 495; s++) {
    const pos = combUnrank4(s);
    let k = 0;
    let e = 0;
    for (let i = 0; i < 12; i++) {
      if (k < 4 && pos[k] === i) { ep[i] = 8 + k; k++; }
      else { ep[i] = e; e++; }
    }
    for (let m = 0; m < 18; m++) {
      const p = m * 12;
      for (let to = 0; to < 12; to++) ne[to] = ep[EPM[p + to]];
      const npos: number[] = [];
      for (let i = 0; i < 12; i++) if (ne[i] >= 8) npos.push(i);
      tab[s * 18 + m] = combRank4(npos);
    }
  }
  return tab;
}
// Phase-2 moves in 18-move numbering: U,U2,U',D,D2,D',R2,F2,L2,B2.
const G1: number[] = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16];
const G1_FACE: number[] = G1.map((m) => (m / 3) | 0);

function buildCornerMove(): Uint16Array {
  const tab = new Uint16Array(40320 * 10);
  const cp = new Array(8);
  const nc = new Array(8);
  for (let p = 0; p < 40320; p++) {
    const u = permUnrank(p, 8);
    for (let i = 0; i < 8; i++) cp[i] = u[i];
    for (let g = 0; g < 10; g++) {
      const o = G1[g] * 8;
      for (let to = 0; to < 8; to++) nc[to] = cp[CPM[o + to]];
      tab[p * 10 + g] = permRank(nc);
    }
  }
  return tab;
}
function buildEdgeMove(): Uint16Array {
  const tab = new Uint16Array(40320 * 10);
  const ep = new Array(12);
  const ne = new Array(12);
  for (let p = 0; p < 40320; p++) {
    const u = permUnrank(p, 8);
    for (let i = 0; i < 8; i++) ep[i] = u[i];
    for (let i = 8; i < 12; i++) ep[i] = i;
    for (let g = 0; g < 10; g++) {
      const q = G1[g] * 12;
      for (let to = 0; to < 12; to++) ne[to] = ep[EPM[q + to]];
      tab[p * 10 + g] = permRank(ne.slice(0, 8));
    }
  }
  return tab;
}
function buildSlicePermMove(): Uint8Array {
  const tab = new Uint8Array(24 * 10);
  const ep = new Array(12);
  const ne = new Array(12);
  for (let p = 0; p < 24; p++) {
    const u = permUnrank(p, 4);
    for (let i = 0; i < 8; i++) ep[i] = i;
    for (let i = 0; i < 4; i++) ep[8 + i] = 8 + u[i];
    for (let g = 0; g < 10; g++) {
      const q = G1[g] * 12;
      for (let to = 0; to < 12; to++) ne[to] = ep[EPM[q + to]];
      tab[p * 10 + g] = permRank([ne[8] - 8, ne[9] - 8, ne[10] - 8, ne[11] - 8]);
    }
  }
  return tab;
}

// ---------------------------------------------------------------------------
// Pruning tables: breadth-first search from the goal over a move table.
// bfsProduct covers a pair of coordinates (index = a*nB + b).
// ---------------------------------------------------------------------------
function bfsSingle(tab: Uint16Array | Uint8Array, n: number, nMoves: number, goal: number): Int8Array {
  const dist = new Int8Array(n).fill(-1);
  const q = new Int32Array(n);
  let qh = 0;
  let qt = 0;
  dist[goal] = 0;
  q[qt++] = goal;
  while (qh < qt) {
    const s = q[qh++];
    const d = dist[s] + 1;
    const base = s * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const ns = tab[base + m];
      if (dist[ns] < 0) { dist[ns] = d; q[qt++] = ns; }
    }
  }
  return dist;
}
function bfsProduct(
  tabA: Uint16Array | Uint8Array, nA: number,
  tabB: Uint16Array | Uint8Array, nB: number,
  nMoves: number, goalA: number, goalB: number,
): Int8Array {
  const n = nA * nB;
  const dist = new Int8Array(n).fill(-1);
  const q = new Int32Array(n);
  let qh = 0;
  let qt = 0;
  const g = goalA * nB + goalB;
  dist[g] = 0;
  q[qt++] = g;
  while (qh < qt) {
    const s = q[qh++];
    const a = (s / nB) | 0;
    const b = s - a * nB;
    const d = dist[s] + 1;
    const ba = a * nMoves;
    const bb = b * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const ns = tabA[ba + m] * nB + tabB[bb + m];
      if (dist[ns] < 0) { dist[ns] = d; q[qt++] = ns; }
    }
  }
  return dist;
}

// Build all tables once (module scope, shared by the 10 cubes).
const FLIP_MOVE = buildFlipMove();
const TWIST_MOVE = buildTwistMove();
const SLICE_MOVE = buildSliceMove();
const CORNER_MOVE = buildCornerMove();
const EDGE_MOVE = buildEdgeMove();
const SLICE_PERM_MOVE = buildSlicePermMove();

// Phase-1 pruning: (slice, twist) and (slice, flip).
const SLICE_TWIST = bfsProduct(SLICE_MOVE, 495, TWIST_MOVE, 2187, 18, SLICE_SOLVED, 0);
const SLICE_FLIP = bfsProduct(SLICE_MOVE, 495, FLIP_MOVE, 2048, 18, SLICE_SOLVED, 0);
// Phase-2 pruning: singles and joints.
const CORNER_PRUNE = bfsSingle(CORNER_MOVE, 40320, 10, 0);
const EDGE_PRUNE = bfsSingle(EDGE_MOVE, 40320, 10, 0);
const SLICE_PERM_PRUNE = bfsSingle(SLICE_PERM_MOVE, 24, 10, 0);
const CORNER_SLICE = bfsProduct(CORNER_MOVE, 40320, SLICE_PERM_MOVE, 24, 10, 0, 0);
const EDGE_SLICE = bfsProduct(EDGE_MOVE, 40320, SLICE_PERM_MOVE, 24, 10, 0, 0);

// Joint (cornerPerm, edgePerm) pruning table, BFS to depth 8, stored in an
// open-addressing hash table (the full 40320^2 array would be 1.6G entries).
// A hit gives the exact distance in the (corner, edge) relaxation; a miss
// proves the distance is at least 9, so 9 is an admissible floor.
const JOINT_BITS = 24;
const JOINT_SIZE = 1 << JOINT_BITS;
const JOINT_MASK = JOINT_SIZE - 1;
const JOINT_MAX_DEPTH = 8;
const jointKeys = new Int32Array(JOINT_SIZE).fill(-1);
const jointVals = new Int8Array(JOINT_SIZE);
function jointGet(key: number): number {
  let slot = (Math.imul(key, 2654435761) >>> 0) & JOINT_MASK;
  for (;;) {
    const k = jointKeys[slot];
    if (k === -1) return -1;
    if (k === key) return jointVals[slot];
    slot = (slot + 1) & JOINT_MASK;
  }
}
function jointPut(key: number, val: number): boolean {
  let slot = (Math.imul(key, 2654435761) >>> 0) & JOINT_MASK;
  for (;;) {
    const k = jointKeys[slot];
    if (k === -1) { jointKeys[slot] = key; jointVals[slot] = val; return true; }
    if (k === key) return false;
    slot = (slot + 1) & JOINT_MASK;
  }
}
let JOINT_COUNT = 0;
{
  const q = new Int32Array(JOINT_SIZE);
  let qh = 0;
  let qt = 1;
  let depth = 0;
  q[0] = 0;
  jointPut(0, 0);
  JOINT_COUNT = 1;
  while (qh < qt && depth < JOINT_MAX_DEPTH) {
    const levelEnd = qt;
    depth++;
    while (qh < levelEnd) {
      const key = q[qh++];
      const cp = (key / 40320) | 0;
      const ep = key - cp * 40320;
      for (let g = 0; g < 10; g++) {
        const nk = CORNER_MOVE[cp * 10 + g] * 40320 + EDGE_MOVE[ep * 10 + g];
        if (jointPut(nk, depth)) q[qt++] = nk;
      }
    }
  }
  JOINT_COUNT = qt;
}

// ---------------------------------------------------------------------------
// Phase-1 IDA* search: collect up to P1_MAX_SOLUTIONS solutions.
// Move pruning: never the same face twice in a row, and never X, opp(X), X
// (that pattern rewrites to X2, opp(X), one move shorter).
// ---------------------------------------------------------------------------
function p1Heu(f: number, t: number, s: number): number {
  const a = SLICE_TWIST[s * 2187 + t];
  const b = SLICE_FLIP[s * 2048 + f];
  return a > b ? a : b;
}

let p1Nodes = 0;
let p1Capped = false;
let p1Done = false;
let p1Target = 0;
let p1Sols: number[][] = [];
let p1Seen = new Set<string>();
const p1Path = new Int8Array(32);

function p1Dfs(f: number, t: number, s: number, len: number, maxLen: number, lastFace: number, prevFace: number): void {
  if (p1Done || p1Capped) return;
  if (++p1Nodes > P1_NODE_CAP) { p1Capped = true; return; }
  const h = p1Heu(f, t, s);
  if (h === 0) {
    const key = Array.from(p1Path.slice(0, len)).join(',');
    if (!p1Seen.has(key)) {
      p1Seen.add(key);
      p1Sols.push(Array.from(p1Path.slice(0, len)));
      if (p1Sols.length >= p1Target) p1Done = true;
    }
    return;
  }
  if (len >= maxLen || h > maxLen - len) return;
  for (let m = 0; m < 18; m++) {
    const face = (m / 3) | 0;
    if (face === lastFace) continue;
    if (prevFace >= 0 && face === prevFace && lastFace === oppFace(face)) continue;
    p1Path[len] = m;
    p1Dfs(FLIP_MOVE[f * 18 + m], TWIST_MOVE[t * 18 + m], SLICE_MOVE[s * 18 + m], len + 1, maxLen, face, lastFace);
    if (p1Done || p1Capped) return;
  }
}

function searchPhase1(f: number, t: number, s: number): number[][] {
  p1Nodes = 0;
  p1Capped = false;
  p1Done = false;
  p1Sols = [];
  p1Seen = new Set<string>();
  let depth = p1Heu(f, t, s);
  let foundDepth = -1;
  while (depth <= 14 && !p1Capped) {
    p1Target = 6;
    p1Done = false;
    p1Dfs(f, t, s, 0, depth, -1, -1);
    if (p1Sols.length > 0) { foundDepth = depth; break; }
    depth++;
  }
  if (foundDepth >= 0) {
    // One and two moves deeper: a slightly longer phase 1 often leaves a
    // much shorter phase 2. Collect until the totals below, budget permitting.
    const extraLevels: number[][] = [[40, 1], [120, 2], [P1_MAX_SOLUTIONS, 3]];
    for (const [target, extra] of extraLevels) {
      if (p1Capped) break;
      if (p1Sols.length >= target) continue;
      p1Target = target;
      p1Done = false;
      p1Dfs(f, t, s, 0, foundDepth + extra, -1, -1);
    }
  }
  p1Sols.sort((a, b) => a.length - b.length);
  return p1Sols;
}

// ---------------------------------------------------------------------------
// Phase-2 IDA* search inside G1.
// ---------------------------------------------------------------------------
function p2Heu(cp: number, ep: number, sp: number): number {
  const j = jointGet(cp * 40320 + ep);
  let h = j >= 0 ? j : JOINT_MAX_DEPTH + 1;
  const c = CORNER_PRUNE[cp];
  if (c > h) h = c;
  const e = EDGE_PRUNE[ep];
  if (e > h) h = e;
  const s = SLICE_PERM_PRUNE[sp];
  if (s > h) h = s;
  const cs = CORNER_SLICE[cp * 24 + sp];
  if (cs > h) h = cs;
  const es = EDGE_SLICE[ep * 24 + sp];
  if (es > h) h = es;
  return h;
}

let p2Nodes = 0;
let p2Cap = 0;
let p2Capped = false;
let p2Found: number[] | null = null;
const p2Path = new Int8Array(32);

// Transposition table for phase-2 IDA*: for each visited G1 state it remembers
// the largest remaining depth whose subtree was fully explored without a
// solution, so a later visit with no more remaining depth left is pruned.
// Direct-mapped (one slot per hash, overwrite on collision): no probing, so
// it can never loop, and a lookup is a single array read. Keyed by the full
// state (cornerPerm, edgePerm, slicePerm); cleared per cube.
const TT_BITS = 22;
const TT_SIZE = 1 << TT_BITS;
const TT_MASK = TT_SIZE - 1;
const ttKeys = new Float64Array(TT_SIZE).fill(-1);
const ttVals = new Int8Array(TT_SIZE).fill(-1);
function ttSlot(cp: number, ep: number, sp: number): number {
  let h = Math.imul(cp * 40320 + ep, 2654435761) ^ Math.imul(sp + 1, 2246822519);
  h ^= h >>> 13;
  return (h >>> 0) & TT_MASK;
}
function ttGet(cp: number, ep: number, sp: number): number {
  const slot = ttSlot(cp, ep, sp);
  return ttKeys[slot] === (cp * 40320 + ep) * 24 + sp ? ttVals[slot] : -1;
}
function ttPut(cp: number, ep: number, sp: number, remaining: number): void {
  const slot = ttSlot(cp, ep, sp);
  const key = (cp * 40320 + ep) * 24 + sp;
  if (ttKeys[slot] === key) {
    if (remaining > ttVals[slot]) ttVals[slot] = remaining;
  } else {
    ttKeys[slot] = key;
    ttVals[slot] = remaining;
  }
}

function p2Dfs(cp: number, ep: number, sp: number, len: number, maxLen: number, lastFace: number, prevFace: number): void {
  if (p2Found !== null || p2Capped) return;
  if (++p2Nodes > p2Cap) { p2Capped = true; return; }
  const h = p2Heu(cp, ep, sp);
  if (h === 0) {
    p2Found = Array.from(p2Path.slice(0, len));
    return;
  }
  const remaining = maxLen - len;
  if (len >= maxLen || h > remaining) return;
  if (ttGet(cp, ep, sp) >= remaining) return;
  // Try the most promising moves first: order children by their heuristic.
  const order = new Int8Array(10);
  const oheu = new Int8Array(10);
  let on = 0;
  for (let g = 0; g < 10; g++) {
    const face = G1_FACE[g];
    if (face === lastFace) continue;
    if (prevFace >= 0 && face === prevFace && lastFace === oppFace(face)) continue;
    const ch = p2Heu(CORNER_MOVE[cp * 10 + g], EDGE_MOVE[ep * 10 + g], SLICE_PERM_MOVE[sp * 10 + g]);
    let i = on;
    while (i > 0 && oheu[i - 1] > ch) { order[i] = order[i - 1]; oheu[i] = oheu[i - 1]; i--; }
    order[i] = g;
    oheu[i] = ch;
    on++;
  }
  for (let oi = 0; oi < on; oi++) {
    const g = order[oi];
    p2Path[len] = G1[g];
    p2Dfs(CORNER_MOVE[cp * 10 + g], EDGE_MOVE[ep * 10 + g], SLICE_PERM_MOVE[sp * 10 + g], len + 1, maxLen, G1_FACE[g], lastFace);
    if (p2Found !== null || p2Capped) return;
  }
  // Fully explored without a solution (and not cut off by the node cap):
  // remember it so no later search re-does this subtree within this depth.
  ttPut(cp, ep, sp, remaining);
}

function searchPhase2(cp: number, ep: number, sp: number, maxLen: number, nodeCap: number): number[] | null {
  p2Nodes = 0;
  p2Cap = nodeCap;
  p2Capped = false;
  p2Found = null;
  let depth = p2Heu(cp, ep, sp);
  if (depth > maxLen) return null;
  while (depth <= maxLen) {
    p2Dfs(cp, ep, sp, 0, depth, -1, -1);
    if (p2Found !== null || p2Capped) break;
    depth++;
  }
  return p2Found;
}

// ---------------------------------------------------------------------------
// Solve one cube.
// ---------------------------------------------------------------------------
function solveOne(facelets: string): number[] {
  const cube = fromFacelets(facelets);
  if (cube === null) return [];
  ttKeys.fill(-1);
  ttVals.fill(-1);
  const f0 = flipOf(cube.eo);
  const t0 = twistOf(cube.co);
  const s0 = sliceOf(cube.ep);
  const p1sols = searchPhase1(f0, t0, s0);
  // Rank candidates by their estimated total (phase-1 length + phase-2 lower
  // bound) and try the most promising first. Two passes: a cheap probe over
  // many candidates first (an easy phase 2 solves far below the probe cap,
  // while a hard one would swallow the whole budget), then a deep attempt on
  // the candidates the probe could not rule out.
  interface Cand { p1: number[]; cp: number; ep: number; sp: number; est: number; done: boolean; }
  const cands: Cand[] = [];
  const seenEnd = new Set<string>();
  for (const p1 of p1sols) {
    let st = cube;
    for (const m of p1) st = applyMove(st, m);
    const cp0 = permRank(st.cp);
    const ep0 = permRank(st.ep.slice(0, 8));
    const sp0 = permRank([st.ep[8] - 8, st.ep[9] - 8, st.ep[10] - 8, st.ep[11] - 8]);
    const key = cp0 + ',' + ep0 + ',' + sp0;
    if (seenEnd.has(key)) continue;
    seenEnd.add(key);
    cands.push({ p1, cp: cp0, ep: ep0, sp: sp0, est: p1.length + p2Heu(cp0, ep0, sp0), done: false });
  }
  cands.sort((a, b) => (a.est - b.est) || (a.p1.length - b.p1.length));
  let best: number[] | null = null;
  let bestLen = 1000000;
  let spent = p1Nodes;
  const tryOne = (c: Cand, cap: number): void => {
    if (c.done) return;
    if (c.p1.length >= bestLen) return;
    if (c.est >= bestLen) return; // cannot beat the incumbent: est is a lower bound
    const maxP2 = Math.min(bestLen - c.p1.length - 1, P2_MAX_DEPTH);
    if (maxP2 < 0) return;
    const use = Math.min(cap, CUBE_NODE_CAP - spent);
    if (use <= 0) return;
    const p2 = searchPhase2(c.cp, c.ep, c.sp, maxP2, use);
    spent += p2Nodes;
    if (!p2Capped && p2 === null) c.done = true; // proven: no solution within maxP2
    if (p2 !== null) {
      best = [...c.p1, ...p2];
      bestLen = best.length;
    }
  };
  for (let i = 0; i < cands.length && i < P2_MAX_CANDIDATES; i++) {
    if (spent >= CUBE_NODE_CAP || bestLen <= EARLY_EXIT_LEN) break;
    tryOne(cands[i], P2_PROBE_CAP);
  }
  for (const c of cands) {
    if (spent >= CUBE_NODE_CAP || bestLen <= EARLY_EXIT_LEN) break;
    tryOne(c, P2_DEEP_CAP);
  }
  // Last resort: if nothing solved yet, give the best-est unresolved
  // candidate the remaining node budget.
  if (best === null) {
    for (const c of cands) {
      if (c.done) continue;
      if (spent >= CUBE_NODE_CAP) break;
      tryOne(c, Math.min(3000000, CUBE_NODE_CAP - spent));
      if (best !== null) break;
    }
  }
  return best === null ? [] : best;
}

// ---------------------------------------------------------------------------
// Main: solve every instance in the input directory.
// ---------------------------------------------------------------------------
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT_DIR).sort()) {
  const text = readFileSync(join(INPUT_DIR, id, 'cube.txt'), 'utf8').trim();
  const moves = solveOne(text);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), moves.map((m) => MOVE_NAMES[m]).join(' ') + '\n');
}
