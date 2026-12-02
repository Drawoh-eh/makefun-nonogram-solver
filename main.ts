/*
 * Nonogram solver for make.fun bounty.
 * Plain JavaScript in a .ts file (Node 22+ erasable types only; no types used).
 * Reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt.
 * Deterministic: search decisions use fixed node/line-solve budgets only,
 * never wall-clock, so repeated runs are byte-identical.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

// ---------------- tunables (deterministic budgets) ----------------
const PLACE_ENV = process.env.NONO_PLACE ? parseInt(process.env.NONO_PLACE, 10) : null; // branch on whole-line placements at/below this count
const PROBE_CANDIDATES = parseInt(process.env.NONO_PROBE || '12', 10);     // max cells probed per search node
const PER_PUZZLE_CAP = 1000000;   // line-solve budget per puzzle (both passes)
const GLOBAL_POOL = 1350000;     // line-solve budget across the set (worst set ~46s CPU measured; pool is the binding constraint vs the 60s wall)
const MIN_BUDGET = 40000;
const PASS1_BUDGET = 100000;      // first-pass budget per puzzle

// ---------------- line automaton ----------------
// States: between(b) b=0..m ; sep(b) b=1..m (separator required) ;
// in(b,r) r=1..clues[b]-1 (inside block b, r fills remaining incl. current).
function buildAutomaton(clues) {
  const m = clues.length;
  const inBase = [];
  let S = (m + 1) + m;
  for (let b = 0; b < m; b++) { inBase.push(S); S += Math.max(0, clues[b] - 1); }
  const transFill = new Int32Array(S).fill(-1);
  const transEmpty = new Int32Array(S).fill(-1);
  const accept = new Uint8Array(S);
  const sep = (b) => m + b;
  for (let b = 0; b <= m; b++) {
    transEmpty[b] = b;
    if (b < m) transFill[b] = clues[b] === 1 ? sep(b + 1) : inBase[b] + clues[b] - 2;
  }
  for (let b = 1; b <= m; b++) transEmpty[sep(b)] = b;
  for (let b = 0; b < m; b++) {
    for (let r = 1; r <= clues[b] - 1; r++) {
      transFill[inBase[b] + r - 1] = r - 1 === 0 ? sep(b + 1) : inBase[b] + r - 2;
    }
  }
  accept[m] = 1;
  if (m >= 1) accept[sep(m)] = 1;
  return { S, transFill, transEmpty, accept, start: 0, m };
}

// Forward/backward reachability for one line. Fills ctx.fwd / ctx.bwd.
function computeFwdBwd(auto, known, n, ctx) {
  const S = auto.S, tF = auto.transFill, tE = auto.transEmpty, acc = auto.accept;
  const fwd = ctx.fwd, bwd = ctx.bwd;
  const total = (n + 1) * S;
  fwd.fill(0, 0, total);
  bwd.fill(0, 0, total);
  fwd[auto.start] = 1;
  for (let i = 0; i < n; i++) {
    const k = known[i], base = i * S, next = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s]) continue;
      if (k !== 1) { const e = tE[s]; if (e >= 0) fwd[next + e] = 1; }
      if (k !== 0) { const f = tF[s]; if (f >= 0) fwd[next + f] = 1; }
    }
  }
  let anyAcc = false;
  const nb = n * S;
  for (let s = 0; s < S; s++) {
    if (acc[s]) { bwd[nb + s] = 1; if (fwd[nb + s]) anyAcc = true; }
  }
  if (!anyAcc) return false;
  for (let i = n - 1; i >= 0; i--) {
    const k = known[i], base = i * S, next = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let ok = 0;
      if (k !== 1) { const e = tE[s]; if (e >= 0 && bwd[next + e]) ok = 1; }
      if (!ok && k !== 0) { const f = tF[s]; if (f >= 0 && bwd[next + f]) ok = 1; }
      bwd[base + s] = ok;
    }
  }
  return bwd[auto.start] === 1;
}

function enumPlacements(auto, known, n, ctx, cap) {
  const out = [];
  if (cap <= 0) return out;
  if (!computeFwdBwd(auto, known, n, ctx)) return out;
  const S = auto.S, tF = auto.transFill, tE = auto.transEmpty, acc = auto.accept;
  const bwd = ctx.bwd, cur = ctx.placementCur;
  (function rec(i, s) {
    if (out.length >= cap) return;
    if (i === n) { if (acc[s]) out.push(Int8Array.from(cur.subarray(0, n))); return; }
    const k = known[i], next = (i + 1) * S;
    if (k !== 1) { const e = tE[s]; if (e >= 0 && bwd[next + e]) { cur[i] = 0; rec(i + 1, e); } }
    if (out.length >= cap) return;
    if (k !== 0) { const f = tF[s]; if (f >= 0 && bwd[next + f]) { cur[i] = 1; rec(i + 1, f); } }
  })(0, auto.start);
  return out;
}

// ---------------- block-position line DP ----------------
// A[b][i]: weight of ways to place first b blocks in cells < i, free at i
//   (cell i-1 empty or i==0). B[b][i]: weight of ways to place blocks b..
//   in cells i..n-1, free at i. Weights w1c/w0c per cell (hard 0/1 for knowns).
// With probability weights (w0+w1=1) all values stay in [0,1]; with unit
// weights they are placement counts (doubles; zero vs nonzero stays exact).
function lineDP(blocks, known, n, w1c, w0c, ctx) {
  const m = blocks.length;
  const A = ctx.dpA, B = ctx.dpB, bp = ctx.blockProd;
  const W1 = n + 1;
  const pre = ctx.dpPre, minI = ctx.dpMinI, maxI = ctx.dpMaxI;
  pre[0] = 0;
  for (let b = 0; b < m; b++) pre[b + 1] = pre[b] + blocks[b];
  for (let b = 0; b <= m; b++) {
    minI[b] = b === 0 ? 0 : pre[b] + b;
    maxI[b] = b === m ? n : n - ((pre[m] - pre[b]) + (m - b) - 1);
  }
  const bLoAt = ctx.dpBLoAt, bHiAt = ctx.dpBHiAt, covLoAt = ctx.dpCovLoAt;
  {
    let lo = 0, hi = 0, cov = 0;
    for (let i = 0; i <= n; i++) {
      while (lo <= m && maxI[lo] < i) lo++;
      while (hi < m && minI[hi + 1] <= i) hi++;
      while (cov < m && maxI[cov] + blocks[cov] - 1 < i) cov++;
      bLoAt[i] = lo; bHiAt[i] = hi; covLoAt[i] = cov;
    }
  }
  // block products over feasible starts only
  for (let b = 0; b < m; b++) {
    const k = blocks[b], base = b * W1;
    const hi = Math.min(maxI[b], n - k);
    for (let i = minI[b]; i <= hi; i++) {
      let p = 1;
      for (let t = i; t < i + k; t++) { p *= w1c[t]; if (p === 0) break; }
      bp[base + i] = p;
    }
  }
  A.fill(0, 0, (m + 1) * W1);
  B.fill(0, 0, (m + 1) * W1);
  A[0] = 1;
  let terminal = 0;
  for (let i = 0; i <= n; i++) {
    for (let b = bLoAt[i]; b <= bHiAt[i]; b++) {
      const val = A[b * W1 + i];
      if (!val) continue;
      if (i < n) A[b * W1 + i + 1] += val * w0c[i];
      if (b < m) {
        const k = blocks[b];
        if (i + k <= n) {
          const p = bp[b * W1 + i];
          if (p > 0) {
            if (i + k === n) { if (b + 1 === m) terminal += val * p; }
            else A[(b + 1) * W1 + i + k + 1] += val * p * w0c[i + k];
          }
        }
      }
    }
  }
  const Z = A[m * W1 + n] + terminal;
  B[m * W1 + n] = 1;
  for (let i = n - 1; i >= 0; i--) B[m * W1 + i] = w0c[i] * B[m * W1 + i + 1];
  for (let i = n - 1; i >= 0; i--) {
    const bHi = Math.min(bHiAt[i], m - 1);
    for (let b = bLoAt[i]; b <= bHi; b++) {
      const k = blocks[b];
      let v = w0c[i] * B[b * W1 + i + 1];
      if (i + k <= n) {
        const p = bp[b * W1 + i];
        if (p > 0) {
          if (i + k === n) { if (b + 1 === m) v += p; }
          else v += p * w0c[i + k] * B[(b + 1) * W1 + i + k + 1];
        }
      }
      B[b * W1 + i] = v;
    }
  }
  return Z;
}

// fillWays[i] / emptyWays[i]: total weight of placements with cell i filled /
// empty, EXCLUDING cell i's own weight (message semantics). With unit weights
// these are placement counts covering / avoiding i.
function lineWays(blocks, known, n, w1c, w0c, ctx, fillWays, emptyWays) {
  const m = blocks.length;
  const A = ctx.dpA, B = ctx.dpB, bp = ctx.blockProd;
  const W1 = n + 1;
  const minI = ctx.dpMinI, maxI = ctx.dpMaxI;
  for (let i = 0; i < n; i++) {
    if (known[i] !== -1) { fillWays[i] = known[i] === 1 ? 1 : 0; emptyWays[i] = known[i] === 0 ? 1 : 0; continue; }
    let ew = 0;
    for (let b = ctx.dpBLoAt[i]; b <= ctx.dpBHiAt[i]; b++) {
      ew += A[b * W1 + i] * B[b * W1 + i + 1];
    }
    for (let b = 1; b <= m; b++) {
      const s = i - blocks[b - 1];
      if (s >= minI[b - 1] && s <= maxI[b - 1]) ew += A[(b - 1) * W1 + s] * bp[(b - 1) * W1 + s] * B[b * W1 + i + 1];
    }
    emptyWays[i] = ew;
    const invW1 = 1 / w1c[i];
    let fw = 0;
    const bHiFw = Math.min(ctx.dpBHiAt[i], m - 1);
    for (let b = ctx.dpCovLoAt[i]; b <= bHiFw; b++) {
      const k = blocks[b];
      const sLo = Math.max(minI[b], i - k + 1), sHi = Math.min(maxI[b], i, n - k);
      const bBase = b * W1;
      for (let s = sLo; s <= sHi; s++) {
        const a = A[bBase + s];
        if (!a) continue;
        const pEx = bp[bBase + s] * invW1;
        if (!pEx) continue;
        let tail;
        if (s + k === n) tail = b + 1 === m ? 1 : 0;
        else tail = w0c[s + k] * B[(b + 1) * W1 + s + k + 1];
        fw += a * pEx * tail;
      }
    }
    fillWays[i] = fw;
  }
}

function unitWeights(known, n, ctx) {
  const w1c = ctx.w1c, w0c = ctx.w0c;
  for (let i = 0; i < n; i++) {
    if (known[i] === 1) { w1c[i] = 1; w0c[i] = 0; }
    else if (known[i] === 0) { w1c[i] = 0; w0c[i] = 1; }
    else { w1c[i] = 1; w0c[i] = 1; }
  }
}

// Complete line deduction via block DP. Returns -1 contradiction else #changes.
function lineSolve(blocks, known, n, ctx) {
  unitWeights(known, n, ctx);
  const Z = lineDP(blocks, known, n, ctx.w1c, ctx.w0c, ctx);
  if (Z === 0) return -1;
  lineWays(blocks, known, n, ctx.w1c, ctx.w0c, ctx, ctx.fillWays, ctx.emptyWays);
  let nc = 0;
  for (let i = 0; i < n; i++) {
    if (known[i] !== -1) continue;
    const fw = ctx.fillWays[i], ew = ctx.emptyWays[i];
    if (fw > 0 && ew === 0) { ctx.changePos[nc] = i; ctx.changeVal[nc] = 1; nc++; }
    else if (ew > 0 && fw === 0) { ctx.changePos[nc] = i; ctx.changeVal[nc] = 0; nc++; }
    else if (fw === 0 && ew === 0) return -1;
  }
  return nc;
}

function lineMarginals(blocks, known, n, ctx, outMarg) {
  unitWeights(known, n, ctx);
  const Z = lineDP(blocks, known, n, ctx.w1c, ctx.w0c, ctx);
  if (Z === 0) return -Infinity;
  lineWays(blocks, known, n, ctx.w1c, ctx.w0c, ctx, ctx.fillWays, ctx.emptyWays);
  for (let i = 0; i < n; i++) {
    if (known[i] === 1) outMarg[i] = 1;
    else if (known[i] === 0) outMarg[i] = 0;
    else {
      const tot = ctx.fillWays[i] + ctx.emptyWays[i];
      outMarg[i] = tot > 0 ? ctx.fillWays[i] / tot : 0.5;
    }
  }
  return Math.log(Z);
}

// BP line update via block DP. Weights from wArr[wOff+i*wStride] (perp messages).
function lineBP(blocks, known, n, wArr, wOff, wStride, ctx, outMsg) {
  const w1c = ctx.w1c, w0c = ctx.w0c;
  for (let i = 0; i < n; i++) {
    if (known[i] === 1) { w1c[i] = 1; w0c[i] = 0; }
    else if (known[i] === 0) { w1c[i] = 0; w0c[i] = 1; }
    else { const p = wArr[wOff + i * wStride]; w1c[i] = p; w0c[i] = 1 - p; }
  }
  const Z = lineDP(blocks, known, n, w1c, w0c, ctx);
  if (Z === 0) return false;
  lineWays(blocks, known, n, w1c, w0c, ctx, ctx.fillWays, ctx.emptyWays);
  for (let i = 0; i < n; i++) {
    const fw = ctx.fillWays[i], ew = ctx.emptyWays[i];
    if (!(fw >= 0) || !(ew >= 0) || fw === Infinity || ew === Infinity) return false;
    if (fw === 0 && ew === 0) return false;
    let L = Math.log((fw + 1e-300) / (ew + 1e-300));
    if (L > BP_CLAMP) L = BP_CLAMP; else if (L < -BP_CLAMP) L = -BP_CLAMP;
    outMsg[i] = L;
  }
  return true;
}

// ---------------- puzzle context & propagation ----------------
function buildContext(cand, budget) {
  const W = cand.W, H = cand.H;
  const rowAutos = cand.rowClues.map(buildAutomaton);
  const colAutos = cand.colClues.map(buildAutomaton);
  let maxS = 1;
  for (const a of rowAutos) if (a.S > maxS) maxS = a.S;
  for (const a of colAutos) if (a.S > maxS) maxS = a.S;
  const maxN = Math.max(W, H);
  let maxM = 1;
  for (const c of cand.rowClues) maxM = Math.max(maxM, c.length);
  for (const c of cand.colClues) maxM = Math.max(maxM, c.length);
  const rowMarg = [], colMarg = [];
  for (let i = 0; i < H; i++) rowMarg.push(new Float64Array(W));
  for (let j = 0; j < W; j++) colMarg.push(new Float64Array(H));
  return {
    W, H, rowAutos, colAutos, budget,
    rowBlocks: cand.rowClues, colBlocks: cand.colClues,
    dpA: new Float64Array((maxM + 1) * (maxN + 1)),
    dpB: new Float64Array((maxM + 1) * (maxN + 1)),
    blockProd: new Float64Array(maxM * (maxN + 1)),
    w1c: new Float64Array(maxN), w0c: new Float64Array(maxN),
    fillWays: new Float64Array(maxN), emptyWays: new Float64Array(maxN),
    dpPre: new Int32Array(maxM + 1), dpMinI: new Int32Array(maxM + 1), dpMaxI: new Int32Array(maxM + 1),
    dpBLoAt: new Int32Array(maxN + 1), dpBHiAt: new Int32Array(maxN + 1), dpCovLoAt: new Int32Array(maxN + 1),
    fwd: new Uint8Array((maxN + 1) * maxS),
    bwd: new Uint8Array((maxN + 1) * maxS),
    cnt: new Int32Array((maxN + 1) * maxS),
    fwdC: new Float64Array((maxN + 1) * maxS),
    bwdC: new Float64Array((maxN + 1) * maxS),
    rowMarg, colMarg,
    rowLogC: new Float64Array(H), colLogC: new Float64Array(W),
    lineKnown: new Int8Array(maxN),
    changePos: new Int32Array(maxN),
    changeVal: new Int8Array(maxN),
    placementCur: new Int8Array(maxN),
    inq: new Uint8Array(H + W),
    bpInq: new Uint8Array(H + W),
    bpRes: new Float64Array(H + W),
    bpHeapRes: [], bpHeapLine: [],
    active: new Int32Array((maxN + 1) * maxS),
    activeCnt: new Int32Array(maxN + 1),
    touchedF: new Uint8Array((maxN + 1) * maxS),
    touchedB: new Uint8Array((maxN + 1) * maxS),
    dirtyF: new Int32Array((maxN + 1) * maxS),
    dirtyB: new Int32Array((maxN + 1) * maxS),
    bpW0: new Float64Array(maxN),
    bpW1: new Float64Array(maxN),
    bpOut: new Float64Array(maxN),
    topCi: new Int32Array(256), topP: new Float64Array(256), topConf: new Float64Array(256),
    changedLines: [],
    linePrem: new Uint32Array(PREM_WORDS),
    conflictBits: null,
    changedFlag: new Uint8Array(H + W),
    rootContradiction: false,
    attemptNodes: 0, nodeCap: Infinity, attemptAborted: false, jitter: false, rng: null, bpDamp: 0.5, probeCount: PROBE_CANDIDATES, deadlineMs: Infinity, placeMax: 256,
    solveCache: new Map(),
    margCache: new Map(),
    rowU: new Int32Array(H), colU: new Int32Array(W),
    rowC: new Int32Array(H), colC: new Int32Array(W),
    lineSolves: 0, nodes: 0, aborted: false, statBpUpd: 0, statProbes: 0, statForcings: 0, statBpRuns: 0, statMargMiss: 0, statPropLines: 0,
    activity: new Float64Array(W * H), actInc: 1, actMax: 0,
    decisionCells: [],
    bestUnknown: Infinity, bestCells: null,
  };
}

function extractLine(ctx, cells, isRow, idx, out) {
  const W = ctx.W, H = ctx.H;
  if (isRow) { const base = idx * W; for (let j = 0; j < W; j++) out[j] = cells[base + j]; }
  else { for (let i = 0; i < H; i++) out[i] = cells[i * W + idx]; }
}

function lineHash(line, known, n) {
  let h = Math.imul(line + 1, 2654435761);
  for (let i = 0; i < n; i++) h = Math.imul(h ^ (known[i] + 1), 16777619);
  return h >>> 0;
}
function cacheGet(cache, line, known, n) {
  const bucket = cache.get(lineHash(line, known, n));
  if (!bucket) return null;
  for (const e of bucket) {
    const k = e.known;
    let same = true;
    for (let i = 0; i < n; i++) if (k[i] !== known[i]) { same = false; break; }
    if (same) return e.entry;
  }
  return null;
}
function cacheSet(cache, line, known, n, entry) {
  if (cache.size > 40000) cache.clear();
  const h = lineHash(line, known, n);
  let bucket = cache.get(h);
  if (!bucket) { bucket = []; cache.set(h, bucket); }
  bucket.push({ known: Int8Array.from(known.subarray(0, n)), entry });
}

// Returns 0 ok, 1 contradiction, 2 budget-aborted.
function propagate(ctx, state, stack) {
  const W = ctx.W, H = ctx.H, cells = state.cells, prem = state.prem, inq = ctx.inq;
  inq.fill(0);
  ctx.changedLines.length = 0;
  ctx.changedFlag.fill(0);
  for (let i = 0; i < stack.length; i++) inq[stack[i]] = 1;
  const linePrem = ctx.linePrem;
  while (stack.length) {
    const line = stack.pop();
    inq[line] = 0;
    if (ctx.lineSolves >= ctx.budget) { ctx.aborted = true; return 2; }
    const isRow = line < H, idx = isRow ? line : line - H;
    const blocks = isRow ? ctx.rowBlocks[idx] : ctx.colBlocks[idx];
    const n = isRow ? W : H;
    extractLine(ctx, cells, isRow, idx, ctx.lineKnown);
    let entry = cacheGet(ctx.solveCache, line, ctx.lineKnown, n);
    if (!entry) {
      ctx.lineSolves++;
      const nc = lineSolve(blocks, ctx.lineKnown, n, ctx);
      entry = nc < 0
        ? { nc: -1, pos: null, val: null }
        : { nc, pos: Int32Array.from(ctx.changePos.subarray(0, nc)), val: Int8Array.from(ctx.changeVal.subarray(0, nc)) };
      cacheSet(ctx.solveCache, line, ctx.lineKnown, n, entry);
    }
    if (entry.nc === 0) continue;
    // Premise union of this line's known cells: every deduction (or the
    // contradiction) from this line depends on exactly these premises.
    linePrem.fill(0);
    for (let pos = 0; pos < n; pos++) {
      const ci = isRow ? idx * W + pos : pos * W + idx;
      if (cells[ci] !== -1) {
        const base = ci * PREM_WORDS;
        for (let w = 0; w < PREM_WORDS; w++) linePrem[w] |= prem[base + w];
      }
    }
    if (entry.nc < 0) { ctx.conflictBits = linePrem.slice(); return 1; }
    for (let c = 0; c < entry.nc; c++) {
      const pos = entry.pos[c], val = entry.val[c];
      const ci = isRow ? idx * W + pos : pos * W + idx;
      if (cells[ci] === -1) {
        cells[ci] = val;
        const base = ci * PREM_WORDS;
        for (let w = 0; w < PREM_WORDS; w++) prem[base + w] = linePrem[w];
        state.unknown--;
        const rl = isRow ? idx : pos;
        const cl = H + (isRow ? pos : idx);
        if (!ctx.changedFlag[rl]) { ctx.changedFlag[rl] = 1; ctx.changedLines.push(rl); }
        if (!ctx.changedFlag[cl]) { ctx.changedFlag[cl] = 1; ctx.changedLines.push(cl); }
        const perp = isRow ? H + pos : pos;
        if (!inq[perp]) { inq[perp] = 1; stack.push(perp); }
      } else if (cells[ci] !== val) {
        const conf = linePrem.slice();
        const base = ci * PREM_WORDS;
        for (let w = 0; w < PREM_WORDS; w++) conf[w] |= prem[base + w];
        ctx.conflictBits = conf;
        return 1;
      }
    }
  }
  return 0;
}

// Premise bitsets for conflict-directed backjumping: prem[ci] = set of
// decision depths responsible for cell ci's value (transitively, via the
// known cells of each deducing line). 16 words = 512 depths; deeper paths
// degrade conservatively to "all depths" (chronological backtracking).
const PREM_WORDS = 16;
function premSetBit(prem, ci, depth) {
  const base = ci * PREM_WORDS;
  if (depth >= 512) { for (let w = 0; w < PREM_WORDS; w++) prem[base + w] = 0xFFFFFFFF; return; }
  prem[base + (depth >> 5)] |= (1 << (depth & 31));
}
function premHas(bits, depth) {
  if (depth >= 512) return true;
  return (bits[depth >> 5] & (1 << (depth & 31))) !== 0;
}
function premClearBit(bits, depth) {
  if (depth < 512) bits[depth >> 5] &= ~(1 << (depth & 31));
}
function premOrInto(dst, src) { for (let w = 0; w < PREM_WORDS; w++) dst[w] |= src[w]; }
function linePremise(ctx, state, line) {
  const W = ctx.W, H = ctx.H, cells = state.cells, prem = state.prem;
  const out = new Uint32Array(PREM_WORDS);
  const isRow = line < H, idx = isRow ? line : line - H;
  const n = isRow ? W : H;
  for (let pos = 0; pos < n; pos++) {
    const ci = isRow ? idx * W + pos : pos * W + idx;
    if (cells[ci] !== -1) {
      const base = ci * PREM_WORDS;
      for (let w = 0; w < PREM_WORDS; w++) out[w] |= prem[base + w];
    }
  }
  return out;
}

// VSIDS-style activity: cells whose decisions participate in conflicts get
// bumped; activity persists across restarts and biases candidate choice.
function bumpConflict(ctx, S) {
  const inc = ctx.actInc;
  for (let w = 0; w < PREM_WORDS; w++) {
    let word = S[w];
    while (word) {
      const bit = word & -word;
      const depth = w * 32 + (31 - Math.clz32(bit));
      const cells = ctx.decisionCells[depth];
      if (cells) {
        for (const ci of cells) {
          ctx.activity[ci] += inc;
          if (ctx.activity[ci] > ctx.actMax) ctx.actMax = ctx.activity[ci];
        }
      }
      word ^= bit;
    }
  }
  ctx.actInc = inc * 1.05;
  if (ctx.actInc > 1e100) {
    for (let i = 0; i < ctx.activity.length; i++) ctx.activity[i] *= 1e-100;
    ctx.actMax *= 1e-100;
    ctx.actInc = 1;
  }
}

function copyState(state) {
  return { cells: state.cells.slice(), unknown: state.unknown, prem: state.prem.slice() };
}

function applyPlacement(ctx, state, isRow, idx, pl, depth) {
  const child = copyState(state);
  const W = ctx.W, H = ctx.H;
  const queue = [];
  const n = isRow ? W : H;
  for (let pos = 0; pos < n; pos++) {
    const ci = isRow ? idx * W + pos : pos * W + idx;
    if (child.cells[ci] === -1) {
      child.cells[ci] = pl[pos];
      premSetBit(child.prem, ci, depth);
      child.unknown--;
      queue.push(isRow ? H + pos : pos);
    } else if (child.cells[ci] !== pl[pos]) {
      const conf = new Uint32Array(PREM_WORDS);
      const base = ci * PREM_WORDS;
      for (let w = 0; w < PREM_WORDS; w++) conf[w] = child.prem[base + w];
      premSetBit(conf, 0, depth);
      return { conflict: conf };
    }
  }
  return { state: child, queue };
}

function probeCell(ctx, state, ci, val, depth) {
  ctx.statProbes++;
  const child = copyState(state);
  child.cells[ci] = val;
  premSetBit(child.prem, ci, depth);
  child.unknown--;
  const W = ctx.W, H = ctx.H;
  const row = (ci / W) | 0, col = ci % W;
  const r = propagate(ctx, child, [row, H + col]);
  return { ok: r === 0, child: r === 0 ? child : null, conflict: r === 1 ? ctx.conflictBits : null, ded: state.unknown - child.unknown };
}

// ---------------- BP (belief propagation) ----------------
// Messages are log-odds stored flat per cell: msgs.row[ci] = row factor's
// message to the cell, msgs.col[ci] = column factor's. Belief log-odds is
// their sum. BP is residual/incremental: only lines whose inputs changed
// are recomputed, up to a deterministic per-node update cap.
const BP_CLAMP = 30;
const BP_DAMP = parseFloat(process.env.NONO_DAMP || '0.5');
const BP_EPS = parseFloat(process.env.NONO_BPEPS || '0.006');
const BP_ROOT_UPDATES = parseInt(process.env.NONO_BPROOT || '20000', 10);
const BP_ROOT_EPS = parseFloat(process.env.NONO_BPROOTEPS || '0.002');
const BP_NODE_UPDATES = parseInt(process.env.NONO_BPUPD || '700', 10);
const BP_RUNS_PER_NODE = parseInt(process.env.NONO_BPRUNS || '2', 10);
const BP_RHO = parseFloat(process.env.NONO_RHO || '0');

function sigmoid(x) { return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)); }

// Priority residual BP: always update the line whose inputs changed most
// (max-heap on residuals, deterministic tie-break by line index). Stops when
// the largest residual drops below eps or the update cap is hit.
function bpUpdate(ctx, state, msgs, dirtyLines, maxUpdates, eps) {
  const W = ctx.W, H = ctx.H, cells = state.cells;
  const res = ctx.bpRes;
  const heapR = ctx.bpHeapRes, heapL = ctx.bpHeapLine;
  heapR.length = 0; heapL.length = 0;
  res.fill(0);
  function heapPush(r, line) {
    let i = heapR.length;
    heapR.push(r); heapL.push(line);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heapR[p] > heapR[i] || (heapR[p] === heapR[i] && heapL[p] < heapL[i])) break;
      const tr = heapR[p]; heapR[p] = heapR[i]; heapR[i] = tr;
      const tl = heapL[p]; heapL[p] = heapL[i]; heapL[i] = tl;
      i = p;
    }
  }
  function heapPop() {
    const topR = heapR[0], topL = heapL[0];
    const lastR = heapR.pop(), lastL = heapL.pop();
    if (heapR.length) {
      heapR[0] = lastR; heapL[0] = lastL;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1;
        let best = i;
        if (l < heapR.length && (heapR[l] > heapR[best] || (heapR[l] === heapR[best] && heapL[l] < heapL[best]))) best = l;
        if (r < heapR.length && (heapR[r] > heapR[best] || (heapR[r] === heapR[best] && heapL[r] < heapL[best]))) best = r;
        if (best === i) break;
        const tr = heapR[best]; heapR[best] = heapR[i]; heapR[i] = tr;
        const tl = heapL[best]; heapL[best] = heapL[i]; heapL[i] = tl;
        i = best;
      }
    }
    return [topR, topL];
  }
  for (const line of dirtyLines) {
    if (res[line] < 1e9) { res[line] = 1e9; heapPush(1e9, line); }
  }
  const known = ctx.lineKnown, out = ctx.bpOut;
  let updates = 0;
  while (heapR.length) {
    if (updates >= maxUpdates) break;
    if (ctx.lineSolves >= ctx.budget) { ctx.aborted = true; return false; }
    const [r, line] = heapPop();
    if (r !== res[line]) continue; // stale entry
    if (r < eps) break;
    res[line] = 0;
    const isRow = line < H, idx = isRow ? line : line - H;
    const n = isRow ? W : H;
    extractLine(ctx, cells, isRow, idx, known);
    let hasUnknown = false;
    for (let i = 0; i < n; i++) if (known[i] === -1) { hasUnknown = true; break; }
    if (!hasUnknown) continue;
    updates++;
    ctx.statBpUpd++;
    ctx.lineSolves += 1;
    if (isRow) {
      const base = idx * W;
      if (!lineBP(ctx.rowBlocks[idx], known, W, msgs.wCol, base, 1, ctx, out)) continue;
      for (let j = 0; j < W; j++) {
        const ci = base + j;
        let nv = (1 - ctx.bpDamp) * out[j] + ctx.bpDamp * msgs.row[ci];
        if (BP_RHO > 0) { nv += BP_RHO * (nv + msgs.col[ci]); if (nv > 30) nv = 30; else if (nv < -30) nv = -30; }
        const delta = Math.abs(nv - msgs.row[ci]);
        msgs.row[ci] = nv;
        msgs.wRow[ci] = sigmoid(nv);
        if (delta > eps) {
          const perp = H + j;
          if (delta > res[perp]) { res[perp] = delta; heapPush(delta, perp); }
        }
      }
    } else {
      if (!lineBP(ctx.colBlocks[idx], known, H, msgs.wRow, idx, W, ctx, out)) continue;
      for (let i = 0; i < H; i++) {
        const ci = i * W + idx;
        let nv = (1 - ctx.bpDamp) * out[i] + ctx.bpDamp * msgs.col[ci];
        if (BP_RHO > 0) { nv += BP_RHO * (nv + msgs.row[ci]); if (nv > 30) nv = 30; else if (nv < -30) nv = -30; }
        const delta = Math.abs(nv - msgs.col[ci]);
        msgs.col[ci] = nv;
        msgs.wCol[ci] = sigmoid(nv);
        if (delta > eps && delta > res[i]) { res[i] = delta; heapPush(delta, i); }
      }
    }
  }
  return true;
}

// ---------------- search ----------------

// Returns: solution state | conflict bitset (Uint32Array) | null (aborted).
function dfs(ctx, state, msgs, dirtyLines, isRoot, depth) {
  if (state.unknown === 0) return state;
  if (ctx.aborted || ctx.attemptAborted) return null;
  const W = ctx.W, H = ctx.H, cells = state.cells;
  let r = propagate(ctx, state, dirtyLines.slice());
  if (r === 2) return null;
  if (r !== 0) { if (isRoot) ctx.rootContradiction = true; bumpConflict(ctx, ctx.conflictBits); return ctx.conflictBits; }
  if (state.unknown === 0) return state;
  if (state.unknown < ctx.bestUnknown) {
    ctx.bestUnknown = state.unknown;
    ctx.bestCells = state.cells.slice();
  }
  msgs = { row: msgs.row.slice(), col: msgs.col.slice(), wRow: msgs.wRow.slice(), wCol: msgs.wCol.slice() };
  ctx.nodes++;
  ctx.attemptNodes++;
  if (ctx.attemptNodes > ctx.nodeCap) { ctx.attemptAborted = true; return null; }

  let bpDirty = ctx.changedLines.slice();
  for (const l of dirtyLines) if (!ctx.changedFlag[l]) bpDirty.push(l);

  // Forcing loop: BP -> probe round; a probe contradiction forces a cell
  // (premise = conflict minus this depth), then re-propagate and repeat.
  // BP runs at most twice per node; later rounds probe with stale beliefs
  // (probing is sound regardless of belief quality).
  let cands = null, topMinorityChild = null, bestLine = -1, bestLogC = Infinity;
  let bpRuns = 0, needBP = true, probeRound = 0;
  for (;;) {
    if (needBP) {
      if (!bpUpdate(ctx, state, msgs, bpDirty, isRoot ? BP_ROOT_UPDATES : BP_NODE_UPDATES, isRoot ? BP_ROOT_EPS : BP_EPS)) return null;
      if (ctx.aborted || ctx.attemptAborted) return null;
      bpRuns++;
      ctx.statBpRuns++;
      needBP = false;
    }

    // Tightest line by placement count (cached marginals).
    const rowU = ctx.rowU, colU = ctx.colU;
    rowU.fill(0); colU.fill(0);
    for (let i = 0; i < H; i++) {
      const base = i * W;
      for (let j = 0; j < W; j++) if (cells[base + j] === -1) { rowU[i]++; colU[j]++; }
    }
    bestLine = -1; bestLogC = Infinity;
    let bestU = Infinity;
    for (let i = 0; i < H; i++) {
      if (rowU[i] === 0) continue;
      extractLine(ctx, cells, true, i, ctx.lineKnown);
      let entry = cacheGet(ctx.margCache, i, ctx.lineKnown, W);
      if (!entry) {
        const marg = new Float64Array(W);
        entry = { logC: lineMarginals(ctx.rowBlocks[i], ctx.lineKnown, W, ctx, marg), marg };
        cacheSet(ctx.margCache, i, ctx.lineKnown, W, entry);
        ctx.lineSolves += 1;
        ctx.statMargMiss++;
      }
      if (entry.logC < bestLogC || (entry.logC === bestLogC && rowU[i] < bestU)) {
        bestLogC = entry.logC; bestU = rowU[i]; bestLine = i;
      }
    }
    for (let j = 0; j < W; j++) {
      if (colU[j] === 0) continue;
      extractLine(ctx, cells, false, j, ctx.lineKnown);
      let entry = cacheGet(ctx.margCache, H + j, ctx.lineKnown, H);
      if (!entry) {
        const marg = new Float64Array(H);
        entry = { logC: lineMarginals(ctx.colBlocks[j], ctx.lineKnown, H, ctx, marg), marg };
        cacheSet(ctx.margCache, H + j, ctx.lineKnown, H, entry);
        ctx.lineSolves += 1;
        ctx.statMargMiss++;
      }
      if (entry.logC < bestLogC || (entry.logC === bestLogC && colU[j] < bestU)) {
        bestLogC = entry.logC; bestU = colU[j]; bestLine = H + j;
      }
    }
    if (ctx.lineSolves >= ctx.budget) { ctx.aborted = true; return null; }
    if (bestLine < 0) return state;
    if (bestLogC === -Infinity) return linePremise(ctx, state, bestLine);
    if (bestLogC <= Math.log(ctx.placeMax)) break; // placement branch below

    // BP-belief candidates (top-K by confidence).
    const K = Math.min(probeRound === 0 ? ctx.probeCount : Math.min(6, ctx.probeCount), state.unknown);
    const topCi = ctx.topCi, topP = ctx.topP, topConf = ctx.topConf;
    let topN = 0;
    for (let i = 0; i < H; i++) {
      const base = i * W;
      for (let j = 0; j < W; j++) {
        const ci = base + j;
        if (cells[ci] !== -1) continue;
        const p = sigmoid(msgs.row[ci] + msgs.col[ci]);
        const conf = Math.abs(p - 0.5) + (ctx.actMax > 0 ? (process.env.NONO_ACTW ? parseFloat(process.env.NONO_ACTW) : 0.2) * (ctx.activity[ci] / ctx.actMax) : 0) + (ctx.jitter ? (ctx.rng() - 0.5) * 0.04 : 0);
        if (topN < K) {
          let pos = topN++;
          while (pos > 0 && topConf[pos - 1] < conf) { topCi[pos] = topCi[pos - 1]; topP[pos] = topP[pos - 1]; topConf[pos] = topConf[pos - 1]; pos--; }
          topCi[pos] = ci; topP[pos] = p; topConf[pos] = conf;
        } else if (K > 0 && conf > topConf[K - 1]) {
          let pos = K - 1;
          while (pos > 0 && topConf[pos - 1] < conf) { topCi[pos] = topCi[pos - 1]; topP[pos] = topP[pos - 1]; topConf[pos] = topConf[pos - 1]; pos--; }
          topCi[pos] = ci; topP[pos] = p; topConf[pos] = conf;
        }
      }
    }
    if (!topN) return state;
    cands = [];
    for (let t = 0; t < topN; t++) cands.push({ ci: topCi[t], p: topP[t] });
    probeRound++;

    // Probe round: minority contradictions force majority values; for the
    // top candidate also probe the majority (its contradiction forces the
    // minority, and both contradicting is a node conflict).
    topMinorityChild = null;
    let forced = null;
    for (let t = 0; t < cands.length; t++) {
      const cand = cands[t];
      const { ci, p } = cand;
      const minority = p >= 0.5 ? 0 : 1;
      cand.minority = minority;
      const rMin = probeCell(ctx, state, ci, minority, depth);
      if (ctx.aborted || ctx.attemptAborted) return null;
      cand.minorityChild = rMin.ok ? rMin.child : null;
      cand.dedMin = rMin.ded;
      if (t === 0) topMinorityChild = cand.minorityChild;
      if (!rMin.ok) {
        const prem = rMin.conflict.slice();
        premClearBit(prem, depth);
        forced = { ci, val: 1 - minority, prem };
        break;
      }
      if (t < 4) {
        const rMaj = probeCell(ctx, state, ci, 1 - minority, depth);
        if (ctx.aborted || ctx.attemptAborted) return null;
        if (!rMaj.ok) {
          const prem = rMaj.conflict.slice();
          premClearBit(prem, depth);
          forced = { ci, val: minority, prem };
          break;
        }
        cand.majorityChild = rMaj.child;
        cand.dedMaj = rMaj.ded;
      }
    }
    if (!forced) {
      if (bpRuns < BP_RUNS_PER_NODE) { needBP = true; continue; }
      break;
    }

    ctx.statForcings++;
    // Apply the forced cell, re-propagate, and loop.
    cells[forced.ci] = forced.val;
    const fbase = forced.ci * PREM_WORDS;
    for (let w = 0; w < PREM_WORDS; w++) state.prem[fbase + w] = forced.prem[w];
    state.unknown--;
    const frow = (forced.ci / W) | 0, fcol = forced.ci % W;
    r = propagate(ctx, state, [frow, H + fcol]);
    if (r === 2) return null;
    if (r !== 0) return ctx.conflictBits;
    if (state.unknown === 0) return state;
    if (state.unknown < ctx.bestUnknown) {
      ctx.bestUnknown = state.unknown;
      ctx.bestCells = state.cells.slice();
    }
    bpDirty = ctx.changedLines.slice();
    if (!ctx.changedFlag[frow]) bpDirty.push(frow);
    if (!ctx.changedFlag[H + fcol]) bpDirty.push(H + fcol);
    if (bpRuns < BP_RUNS_PER_NODE) needBP = true;
  }

  // Branch at this depth: whole-line placements when the tightest line is
  // enumerable, else the most confident cell (majority first).
  if (bestLogC <= Math.log(ctx.placeMax)) {
    const isRow = bestLine < H, idx = isRow ? bestLine : bestLine - H;
    const n = isRow ? W : H;
    const auto = isRow ? ctx.rowAutos[idx] : ctx.colAutos[idx];
    const bestKnown = new Int8Array(n);
    extractLine(ctx, cells, isRow, idx, bestKnown);
    const placements = enumPlacements(auto, bestKnown, n, ctx, ctx.placeMax);
    ctx.lineSolves++;
    if (!placements.length) return linePremise(ctx, state, bestLine);
    const scored = placements.map((pl) => {
      let score = 0;
      for (let pos = 0; pos < n; pos++) {
        const ci = isRow ? idx * W + pos : pos * W + idx;
        const L = msgs.row[ci] + msgs.col[ci];
        score += pl[pos] === 1 ? L : -L;
      }
      if (ctx.jitter) score += (ctx.rng() - 0.5) * 4;
      return { pl, score };
    });
    scored.sort((a, b) => {
      if (a.score !== b.score) return b.score - a.score;
      for (let pos = 0; pos < n; pos++) if (a.pl[pos] !== b.pl[pos]) return a.pl[pos] - b.pl[pos];
      return 0;
    });
    const acc = new Uint32Array(PREM_WORDS);
    for (const { pl } of scored) {
      const dcells = [];
      for (let pos = 0; pos < n; pos++) {
        const ci = isRow ? idx * W + pos : pos * W + idx;
        if (cells[ci] === -1) dcells.push(ci);
      }
      ctx.decisionCells[depth] = dcells;
      const applied = applyPlacement(ctx, state, isRow, idx, pl, depth);
      let S;
      if (applied.conflict) {
        S = applied.conflict;
      } else {
        const res = dfs(ctx, applied.state, msgs, applied.queue, false, depth + 1);
        if (res && res.cells) return res;
        if (!res || ctx.aborted || ctx.attemptAborted) return null;
        S = res;
      }
      bumpConflict(ctx, S);
      if (!premHas(S, depth)) return S;
      premOrInto(acc, S);
    }
    premClearBit(acc, depth);
    return acc;
  }

  let top = cands[0];
  if (process.env.NONO_BRANCH === 'failfirst') {
    let bestScore = -1;
    for (let t = 0; t < Math.min(4, cands.length); t++) {
      const cand = cands[t];
      if (!cand.majorityChild || !cand.minorityChild) continue;
      const score = Math.min(cand.dedMaj, cand.dedMin);
      if (score > bestScore) { bestScore = score; top = cand; }
    }
  }
  const topDirty = [((top.ci / W) | 0), H + (top.ci % W)];
  ctx.decisionCells[depth] = [top.ci];
  const acc = new Uint32Array(PREM_WORDS);
  // Majority child (already probed in the probe round).
  {
    const res = dfs(ctx, top.majorityChild, msgs, topDirty, false, depth + 1);
    if (res && res.cells) return res;
    if (!res || ctx.aborted || ctx.attemptAborted) return null;
    bumpConflict(ctx, res);
    if (!premHas(res, depth)) return res;
    premOrInto(acc, res);
  }
  // Minority child.
  {
    const res = dfs(ctx, top.minorityChild, msgs, topDirty, false, depth + 1);
    if (res && res.cells) return res;
    if (!res || ctx.aborted || ctx.attemptAborted) return null;
    bumpConflict(ctx, res);
    if (!premHas(res, depth)) return res;
    premOrInto(acc, res);
  }
  premClearBit(acc, depth);
  return acc;
}


function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function solveCandidate(cand, budget, attemptOffset, deadlineMs) {
  const ctx = buildContext(cand, budget);
  ctx.deadlineMs = deadlineMs || Infinity;
  const probeTable = [12, 16, 12, 20, 16, 12, 24, 16, 12, 20, 16, 24];
  const placeTable = [256, 1024, 128, 2048, 512, 1024, 256, 4096, 128, 1024, 512, 2048];
  const dampTable = [0.35, 0.3, 0.45, 0.25, 0.4, 0.5, 0.35, 0.3, 0.45, 0.25, 0.4, 0.5];
  const probeOverride = process.env.NONO_PROBE ? PROBE_CANDIDATES : null;
  let lastState = null;
  let attempt = attemptOffset || 0;
  for (; attempt < 60; attempt++) {
    if (ctx.lineSolves >= budget) break;
    ctx.attemptNodes = 0;
    ctx.nodeCap = [400, 900, 2000, 4500, 10000, 22000, 45000][Math.min(attempt, 6)];
    ctx.attemptAborted = false;
    ctx.jitter = attempt > 0;
    ctx.bpDamp = process.env.NONO_DAMP ? parseFloat(process.env.NONO_DAMP) : dampTable[attempt % dampTable.length];
    ctx.probeCount = probeOverride !== null ? probeOverride : probeTable[attempt % probeTable.length];
    ctx.placeMax = PLACE_ENV !== null ? PLACE_ENV : placeTable[attempt % placeTable.length];
    ctx.rng = mulberry32(((attempt + 1) * 2654435761 ^ (cand.W * 131 + cand.H * 17)) >>> 0);
    const state = { cells: new Int8Array(cand.W * cand.H).fill(-1), unknown: cand.W * cand.H, prem: new Uint32Array(cand.W * cand.H * PREM_WORDS) };
    lastState = state;
    const msgs = { row: new Float64Array(cand.W * cand.H), col: new Float64Array(cand.W * cand.H), wRow: new Float64Array(cand.W * cand.H).fill(0.5), wCol: new Float64Array(cand.W * cand.H).fill(0.5) };

    const all = [];
    for (let i = 0; i < cand.H + cand.W; i++) all.push(i);
    const sol = dfs(ctx, state, msgs, all, true, 0);
    if (sol && sol.cells) return { status: 'solved', grid: sol.cells, ctx, state, attempts: attempt + 1, nextAttempt: attempt + 1 };
    if (ctx.rootContradiction) break;
    if (ctx.aborted) break; // budget or wall guard: resume from this attempt
    if (!ctx.attemptAborted) break; // conflict at root: proven unsatisfiable
  }
  const aborted = ctx.aborted || ctx.attemptAborted;
  return { status: aborted ? 'aborted' : 'unsat', rootContradiction: !!ctx.rootContradiction, ctx, state: lastState, attempts: attempt, nextAttempt: ctx.aborted ? attempt + 1 : attempt };
}

// Best-effort well-formed completion of a partial grid (fallback only).
function completeGrid(ctx, cellsIn) {
  const W = ctx.W, H = ctx.H;
  const cells = cellsIn.slice();
  const known = new Int8Array(W);
  for (let i = 0; i < H; i++) {
    const base = i * W;
    for (let j = 0; j < W; j++) known[j] = cellsIn[base + j];
    const pls = enumPlacements(ctx.rowAutos[i], known, W, ctx, 1);
    for (let j = 0; j < W; j++) {
      if (cells[base + j] === -1) cells[base + j] = pls.length ? pls[0][j] : 0;
    }
  }
  for (let i = 0; i < cells.length; i++) if (cells[i] === -1) cells[i] = 0;
  return cells;
}

// ---------------- verification ----------------
function lineCluesFromCells(get, n) {
  const out = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (get(i) === 1) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function cluesEqual(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function verifyGrid(cand, cells) {
  const W = cand.W, H = cand.H;
  for (let i = 0; i < H; i++) {
    const base = i * W;
    if (!cluesEqual(lineCluesFromCells((j) => cells[base + j], W), cand.rowClues[i])) return false;
  }
  for (let j = 0; j < W; j++) {
    if (!cluesEqual(lineCluesFromCells((i) => cells[i * W + j], H), cand.colClues[j])) return false;
  }
  return true;
}

// ---------------- tolerant parser ----------------
function intsOf(line) {
  const m = String(line).match(/-?\d+/g);
  return m ? m.map(Number) : [];
}

function parseClueLine(line) {
  return intsOf(line).filter((x) => x > 0);
}

function clueFits(clues, dim) {
  let sum = 0;
  for (const c of clues) { if (c <= 0) return false; sum += c; }
  if (clues.length > 0) sum += clues.length - 1;
  return sum <= dim;
}

function makeCandidate(W, H, rowLines, colLines) {
  if (W <= 0 || H <= 0 || W > 1000 || H > 1000) return null;
  if (rowLines.length !== H || colLines.length !== W) return null;
  const rowClues = rowLines.map(parseClueLine);
  const colClues = colLines.map(parseClueLine);
  for (const c of rowClues) if (!clueFits(c, W)) return null;
  for (const c of colClues) if (!clueFits(c, H)) return null;
  return { W, H, rowClues, colClues };
}

function parseCandidates(text) {
  const out = [];
  const seen = new Set();
  const push = (cand) => {
    if (!cand) return;
    const key = cand.W + 'x' + cand.H + '|' + JSON.stringify(cand.rowClues) + '|' + JSON.stringify(cand.colClues);
    if (seen.has(key)) return;
    seen.add(key);
    out.push(cand);
  };
  text = String(text).replace(/^\uFEFF/, '');
  const lines = text.split(/\r\n|\r|\n/);
  if (lines.length && lines[lines.length - 1] === '') lines.pop(); // final-newline artifact
  let hIdx = -1;
  for (let i = 0; i < lines.length; i++) if (lines[i].trim() !== '') { hIdx = i; break; }
  if (hIdx < 0) return out;
  const headerInts = intsOf(lines[hIdx]);
  if (headerInts.length < 2) return out;
  const a = headerInts[0], b = headerInts[1];
  const rest = lines.slice(hIdx + 1);

  // Exact official format first: "<width> <height>", H row lines, W column
  // lines, empty clue = "0". If that parses and validates, use only it.
  const exact = makeCandidate(a, b, rest.slice(0, b), rest.slice(b, b + a));
  if (exact && rest.length >= a + b) push(exact);

  const trimEdges = (arr) => {
    let s = 0, e = arr.length;
    while (s < e && arr[s].trim() === '') s++;
    while (e > s && arr[e - 1].trim() === '') e--;
    return arr.slice(s, e);
  };
  const variants = [rest, trimEdges(rest), rest.filter((l) => l.trim() !== '')];

  const dimOrders = [[a, b]];
  if (a !== b) dimOrders.push([b, a]);

  // Candidate priority: trust the header order first (rows-first, then
  // columns-first), then the swapped header order.
  for (const [W, H] of dimOrders) {
    for (const L of variants) {
      if (L.length === H + W) {
        push(makeCandidate(W, H, L.slice(0, H), L.slice(H)));
      } else if (L.length === H + W + 1 && L[H] !== undefined && L[H].trim() === '') {
        const L2 = L.slice(0, H).concat(L.slice(H + 1));
        push(makeCandidate(W, H, L2.slice(0, H), L2.slice(H)));
      }
    }
    for (const L of variants) {
      if (L.length === H + W) {
        push(makeCandidate(W, H, L.slice(W), L.slice(0, W)));
      }
    }
  }
  return out;
}

// ---------------- main ----------------
function gridToText(cand, cells) {
  const W = cand.W, H = cand.H;
  const rows = [];
  for (let i = 0; i < H; i++) {
    let s = '';
    const base = i * W;
    for (let j = 0; j < W; j++) s += cells[base + j] === 1 ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || process.env.INPUT_DIR || '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || process.env.OUTPUT_DIR || '/output';
  const stats = process.env.NONO_STATS === '1';
  const startMs = Date.now();
  const deadlineMs = Infinity; // no wall-clock decisions: budgets are deterministic unit counts
  let entries = [];
  try {
    entries = fs.readdirSync(inputDir, { withFileTypes: true })
      .filter((e) => e.isDirectory()).map((e) => e.name);
  } catch (e) { return; }
  entries.sort((x, y) => (x < y ? -1 : x > y ? 1 : 0));

  const jobs = [];
  for (const name of entries) {
    let text;
    try { text = fs.readFileSync(path.join(inputDir, name, 'puzzle.txt'), 'utf8'); }
    catch (e) { continue; }
    const cands = parseCandidates(text);
    if (!cands.length) {
      // Last-resort format pass: emit an all-empty grid sized from the header.
      const hdr = intsOf(text.split(/\r\n|\r|\n/)[0] || '');
      if (hdr.length >= 2 && hdr[0] > 0 && hdr[1] > 0 && hdr[0] <= 1000 && hdr[1] <= 1000) {
        try {
          fs.mkdirSync(path.join(outputDir, name), { recursive: true });
          fs.writeFileSync(path.join(outputDir, name, 'solution.txt'), ('.'.repeat(hdr[0]) + '\n').repeat(hdr[1]), 'utf8');
        } catch (e) { /* nothing more we can do */ }
      }
      continue;
    }
    jobs.push({
      name, cands, candIdx: 0, nextAttempt: 0,
      chosen: null, fallback: null, fallbackUnknown: Infinity,
      used: 0, nodes: 0, attempts: 0, status: 'none', ms: 0,
    });
  }

  let poolRemaining = GLOBAL_POOL;

  function writeJob(job) {
    const final = job.chosen || job.fallback || { cand: job.cands[0], grid: new Int8Array(job.cands[0].W * job.cands[0].H) };
    try {
      fs.mkdirSync(path.join(outputDir, job.name), { recursive: true });
      fs.writeFileSync(path.join(outputDir, job.name, 'solution.txt'), gridToText(final.cand, final.grid), 'utf8');
    } catch (e) { /* nothing more we can do */ }
  }

  function runJob(job, budget) {
    const t0 = Date.now();
    let remaining = budget;
    while (remaining > 0 && job.candIdx < job.cands.length && !job.chosen) {
      const cand = job.cands[job.candIdx];
      const res = solveCandidate(cand, remaining, job.nextAttempt, deadlineMs);
      const usedNow = res.ctx.lineSolves;
      job.used += usedNow;
      job.nodes += res.ctx.nodes;
      remaining -= usedNow;
      poolRemaining = Math.max(0, poolRemaining - usedNow);
      job.attempts = res.attempts || 0;
      job.status = res.status;
      if (res.status === 'solved' && verifyGrid(cand, res.grid)) {
        job.chosen = { cand, grid: res.grid };
        break;
      }
      if (!res.rootContradiction && res.ctx.bestUnknown < job.fallbackUnknown) {
        job.fallbackUnknown = res.ctx.bestUnknown;
        job.fallback = { cand, grid: completeGrid(res.ctx, res.ctx.bestCells || res.state.cells) };
      }
      if (res.status === 'unsat' || res.rootContradiction) {
        job.candIdx++;
        job.nextAttempt = 0;
      } else {
        job.nextAttempt = res.nextAttempt || 0;
        break; // aborted: keep candidate + attempt for the next pass
      }
    }
    job.ms += Date.now() - t0;
  }

  // Pass 1: moderate budget for every puzzle; write outputs immediately so a
  // well-formed grid exists no matter what happens later.
  jobs.forEach((job, idx) => {
    const jobsLeft = jobs.length - idx;
    const budget = Math.min(PASS1_BUDGET, Math.max(MIN_BUDGET, poolRemaining - MIN_BUDGET * (jobsLeft - 1)));
    runJob(job, budget);
    writeJob(job);
  });

  // Pass 2+: round-robin over unsolved puzzles, resuming each restart
  // sequence where the previous round left off, until the pool is spent.
  for (let round = 0; round < 24; round++) {
    const unsolved = jobs.filter((j) => !j.chosen && j.used < PER_PUZZLE_CAP && j.candIdx < j.cands.length);
    if (!unsolved.length || poolRemaining <= 0) break;
    let progressed = false;
    for (const job of unsolved) {
      if (poolRemaining <= 0) break;
      const budget = Math.min(200000, PER_PUZZLE_CAP - job.used, poolRemaining);
      if (budget <= 0) continue;
      const before = job.used;
      runJob(job, budget);
      writeJob(job);
      if (job.used > before) progressed = true;
    }
    if (!progressed) break;
  }

  if (stats) {
    for (const job of jobs) {
      const final = job.chosen || job.fallback || { cand: job.cands[0] };
      process.stderr.write(JSON.stringify({
        id: job.name, status: job.chosen ? 'solved' : job.status, verified: !!job.chosen,
        lineSolves: job.used, nodes: job.nodes, attempts: job.attempts, ms: job.ms,
        W: final.cand.W, H: final.cand.H,
      }) + '\n');
    }
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) main();

export {
  buildAutomaton, buildContext, propagate, solveCandidate, verifyGrid,
  parseCandidates, completeGrid, gridToText, lineSolve, lineMarginals, lineBP, lineDP, lineWays,
  enumPlacements, extractLine,
};
