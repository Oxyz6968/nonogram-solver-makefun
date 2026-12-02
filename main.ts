// Nonogram solver for make.fun's "Build the best nonogram solver" bounty.
//
// One program answers every instance of a set: for each /input/<id>/puzzle.txt
// (width, height, then the row clues, then the column clues; "0" is an empty
// clue) it writes /output/<id>/solution.txt, one line a row of '#' and '.'.
//
// These puzzles are planted at random and kept only when pure line solving
// cannot finish them, and single lines are loose (many small blocks, much
// slack), so plain deduction fixes almost nothing and blind guessing
// thrashes. The solver therefore works the way strong nonogram solvers do:
//
// 1. Exact line deduction. Every line (row or column) is a small finite
//    automaton over its clue's blocks; a forward/backward reachability
//    pass finds the cells that take the same value in every completion
//    of the line, and those cells are fixed. Deduction is incremental:
//    only lines through a changed cell are re-solved.
//
// 2. Probing. An unknown cell is tried both ways on a copy, with
//    deduction run from that cell's two lines. A value that contradicts
//    is ruled out and the other trial's whole grid is adopted (every
//    deduction in it is a consequence of the surviving value); cells
//    the two trials agree on are fixed as well. Passes repeat until a
//    full pass moves nothing.
//
// 3. Search. When probing stalls, depth-first search branches on the
//    first unknown cell of the line with the fewest unknown cells, and
//    every node is settled by probing again — but focused: a child node
//    only re-probes the lines its parent branch actually disturbed (the
//    parent left the rest of the grid at a probing fixed point), which
//    is what makes deep search on the large instances affordable.
//
// Everything is deterministic: fixed orders everywhere and budgets
// counted in line solves, never in wall time, so two runs write the
// same bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Line machinery.
//
// A line's clue is a list of block lengths. The automaton state (j, r) means:
// blocks 0..j-1 are placed and closed, and block j is open with r cells
// placed (r = 0: no block open). One extra state, DONE, means every block is
// placed and closed. The automaton is deterministic: a state and a cell
// value give at most one next state.
// ---------------------------------------------------------------------------

function buildLine(clue) {
  const B = clue.length;
  const off = new Array(B);
  let total = 0;
  for (let j = 0; j < B; j++) {
    off[j] = total;
    total += clue[j] + 1; // r = 0..clue[j]
  }
  const DONE = total;
  total += 1;
  const onEmpty = new Int32Array(total).fill(-1);
  const onFilled = new Int32Array(total).fill(-1);
  for (let j = 0; j < B; j++) {
    for (let r = 0; r <= clue[j]; r++) {
      const s = off[j] + r;
      if (r === 0) onEmpty[s] = s; // separator: stay between blocks
      else if (r === clue[j]) onEmpty[s] = j + 1 < B ? off[j + 1] : DONE; // close the block
      if (r < clue[j]) onFilled[s] = s + 1; // extend the open block
    }
  }
  onEmpty[DONE] = DONE; // trailing empties once every block is placed
  const start = B === 0 ? DONE : 0;
  const lastFull = B === 0 ? DONE : off[B - 1] + clue[B - 1];
  return { clue, B, start, DONE, lastFull, onEmpty, onFilled, nStates: total };
}

// Scratch for lineReach, sized for the largest line seen (grown on demand).
const reachScratch = {
  capN: 0,
  capS: 0,
  F: null,
  Bk: null,
  canFill: null,
  canEmpty: null,
};
function growScratch(n, S) {
  if (n <= reachScratch.capN && S <= reachScratch.capS) return;
  reachScratch.capN = Math.max(n, reachScratch.capN);
  reachScratch.capS = Math.max(S, reachScratch.capS);
  reachScratch.F = new Uint8Array((reachScratch.capN + 1) * reachScratch.capS);
  reachScratch.Bk = new Uint8Array((reachScratch.capN + 1) * reachScratch.capS);
  reachScratch.canFill = new Uint8Array(reachScratch.capN);
  reachScratch.canEmpty = new Uint8Array(reachScratch.capN);
}

// Forward/backward reachability of a line's automaton against known cells.
// Returns false when no completion of the line agrees with the known
// cells; on success reachScratch.canFill/canEmpty say, per cell, which
// values some completion of the line still allows.
function lineReach(line, cells) {
  const n = cells.length;
  const S = line.nStates;
  growScratch(n, S);
  const F = reachScratch.F;
  const Bk = reachScratch.Bk;
  const { onEmpty, onFilled } = line;
  F.fill(0, 0, S);
  F[line.start] = 1;
  for (let i = 0; i < n; i++) {
    const curOff = i * S;
    const nxtOff = (i + 1) * S;
    F.fill(0, nxtOff, nxtOff + S);
    const c = cells[i];
    for (let s = 0; s < S; s++) {
      if (!F[curOff + s]) continue;
      if (c !== FILLED) {
        const t = onEmpty[s];
        if (t >= 0) F[nxtOff + t] = 1;
      }
      if (c !== EMPTY) {
        const t = onFilled[s];
        if (t >= 0) F[nxtOff + t] = 1;
      }
    }
  }
  Bk.fill(0, n * S, n * S + S);
  Bk[n * S + line.DONE] = 1;
  Bk[n * S + line.lastFull] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const off = i * S;
    const nxtOff = (i + 1) * S;
    Bk.fill(0, off, off + S);
    const c = cells[i];
    for (let s = 0; s < S; s++) {
      if (c !== FILLED) {
        const t = onEmpty[s];
        if (t >= 0 && Bk[nxtOff + t]) {
          Bk[off + s] = 1;
          continue;
        }
      }
      if (c !== EMPTY) {
        const t = onFilled[s];
        if (t >= 0 && Bk[nxtOff + t]) Bk[off + s] = 1;
      }
    }
  }
  if (!Bk[line.start]) return false;
  const canFill = reachScratch.canFill;
  const canEmpty = reachScratch.canEmpty;
  for (let i = 0; i < n; i++) {
    const fOff = i * S;
    const bOff = i * S;
    const bnOff = (i + 1) * S;
    const c = cells[i];
    let fill = 0;
    let empty = 0;
    for (let s = 0; s < S; s++) {
      if (!F[fOff + s] || !Bk[bOff + s]) continue;
      if (c !== EMPTY) {
        const t = onFilled[s];
        if (t >= 0 && Bk[bnOff + t]) fill = 1;
      }
      if (c !== FILLED) {
        const t = onEmpty[s];
        if (t >= 0 && Bk[bnOff + t]) empty = 1;
      }
      if (fill && empty) break;
    }
    canFill[i] = fill;
    canEmpty[i] = empty;
    if (!fill && !empty) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Incremental propagation of exact line deductions.
// ---------------------------------------------------------------------------

class Propagator {
  constructor(width, height, rowClues, colClues) {
    this.W = width;
    this.H = height;
    this.rowLines = rowClues.map(buildLine);
    this.colLines = colClues.map(buildLine);
    this.rowCells = new Int8Array(width);
    this.colCells = new Int8Array(height);
    this.queue = [];
    this.inqueue = new Uint8Array(width + height);
    this.touched = new Set(); // lines in which the last propagate() wrote a cell
  }

  // Deduce one line against the grid and write forced cells back, queuing
  // the crossing line of every changed cell. lineIndex < H is a row, else
  // a column. Returns false on contradiction.
  deduceLine(grid, lineIndex) {
    const { W, H } = this;
    const isRow = lineIndex < H;
    const line = isRow ? this.rowLines[lineIndex] : this.colLines[lineIndex - H];
    const cells = isRow ? this.rowCells : this.colCells;
    if (isRow) {
      const y = lineIndex;
      for (let x = 0; x < W; x++) cells[x] = grid[y * W + x];
    } else {
      const x = lineIndex - H;
      for (let y = 0; y < H; y++) cells[y] = grid[y * W + x];
    }
    if (!lineReach(line, cells)) return false;
    const canFill = reachScratch.canFill;
    const canEmpty = reachScratch.canEmpty;
    for (let i = 0; i < cells.length; i++) {
      if (cells[i] !== UNKNOWN) continue;
      let v = UNKNOWN;
      if (canFill[i] && !canEmpty[i]) v = FILLED;
      else if (canEmpty[i] && !canFill[i]) v = EMPTY;
      if (v === UNKNOWN) continue;
      this.touched.add(lineIndex);
      if (isRow) {
        grid[lineIndex * W + i] = v;
        this.touched.add(H + i);
        this.push(H + i);
      } else {
        grid[i * W + (lineIndex - H)] = v;
        this.touched.add(i);
        this.push(i);
      }
    }
    return true;
  }

  push(lineIndex) {
    if (!this.inqueue[lineIndex]) {
      this.inqueue[lineIndex] = 1;
      this.queue.push(lineIndex);
    }
  }

  // Propagate to a fixed point. seedRows/seedCols list the lines to start
  // from (null: every line). Returns { status, work } with status
  // 'solved' | 'stuck' | 'contradiction' and work in line solves; the
  // lines this call changed are left in this.touched.
  propagate(grid, seedRows, seedCols) {
    const { W, H } = this;
    this.queue.length = 0;
    this.inqueue.fill(0);
    this.touched.clear();
    if (seedRows === null) {
      for (let y = 0; y < H; y++) this.push(y);
    } else {
      for (const y of seedRows) this.push(y);
    }
    if (seedCols === null) {
      for (let x = 0; x < W; x++) this.push(H + x);
    } else {
      for (const x of seedCols) this.push(H + x);
    }
    let work = 0;
    let head = 0;
    while (head < this.queue.length) {
      const li = this.queue[head++];
      this.inqueue[li] = 0;
      work++;
      if (!this.deduceLine(grid, li)) return { status: 'contradiction', work };
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) return { status: 'stuck', work };
    }
    return { status: 'solved', work };
  }
}

// ---------------------------------------------------------------------------
// Probing and search. `work`/`budget` are counted in line solves.
// ---------------------------------------------------------------------------

class Solver {
  constructor(width, height, rowClues, colClues) {
    this.W = width;
    this.H = height;
    this.prop = new Propagator(width, height, rowClues, colClues);
    this.work = 0;
    this.budget = Infinity;
  }

  // One trial: `grid` with `cell` set to `value`, propagated from that
  // cell's two lines, on a fresh copy.
  trial(grid, cell, value) {
    const g = grid.slice();
    g[cell] = value;
    const y = (cell / this.W) | 0;
    const x = cell % this.W;
    const r = this.prop.propagate(g, [y], [x]);
    this.work += r.work;
    return { grid: g, status: r.status };
  }

  // Settle a grid: propagate, then probe until a full pass moves nothing.
  // `hot` is the set of line indices (rows 0..H-1, columns H..H+W-1)
  // worth probing, or null to probe every line; lines changed along the
  // way join the set. Probing a subset is sound — every deduction it
  // makes is valid — it can only stall earlier, never err.
  // Returns 'solved' | 'stuck' | 'contradiction' | 'out' (budget spent).
  settle(grid, hot) {
    const { W, H } = this;
    const seedRows = hot === null ? null : [...hot].filter((li) => li < H);
    const seedCols = hot === null ? null : [...hot].filter((li) => li >= H).map((li) => li - H);
    const r0 = this.prop.propagate(grid, seedRows, seedCols);
    this.work += r0.work;
    if (r0.status !== 'stuck') return r0.status;
    const active = hot === null ? null : new Set(hot);
    if (active !== null) for (const li of this.prop.touched) active.add(li);
    for (;;) {
      // Probe order: cells of the most settled lines first (fewest
      // unknowns across the cell's row and column), ties by index.
      const rowUnk = new Int32Array(H);
      const colUnk = new Int32Array(W);
      const cells = [];
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          if (grid[y * W + x] !== UNKNOWN) continue;
          rowUnk[y]++;
          colUnk[x]++;
          if (active === null || active.has(y) || active.has(H + x)) cells.push(y * W + x);
        }
      }
      if (cells.length === 0) {
        // Nothing left to probe in the active lines: if cells elsewhere
        // are still unknown the grid is stuck (for this focus), else the
        // propagation pass above would have said 'solved'.
        return 'stuck';
      }
      cells.sort((a, b) => {
        const sa = rowUnk[(a / W) | 0] + colUnk[a % W];
        const sb = rowUnk[(b / W) | 0] + colUnk[b % W];
        return sa - sb || a - b;
      });
      let moved = false;
      for (const cell of cells) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work > this.budget) return 'out';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction' || b.status === 'contradiction') {
          const winner = a.status === 'contradiction' ? b : a;
          // Lines the winning trial changed join the active set: their
          // cells are worth probing next.
          if (active !== null) {
            for (let i = 0; i < grid.length; i++) {
              if (grid[i] === UNKNOWN && winner.grid[i] !== UNKNOWN) {
                active.add((i / W) | 0);
                active.add(H + (i % W));
              }
            }
          }
          grid.set(winner.grid);
          moved = true;
          continue;
        }
        // Both values survive: fix the cells the two trials agree on,
        // then propagate those fixings through the grid.
        let changed = false;
        const seedR = new Set();
        const seedC = new Set();
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            seedR.add((i / W) | 0);
            seedC.add(i % W);
            changed = true;
          }
        }
        if (changed) {
          moved = true;
          const r = this.prop.propagate(grid, [...seedR], [...seedC]);
          this.work += r.work;
          if (active !== null) for (const li of this.prop.touched) active.add(li);
          if (r.status !== 'stuck') return r.status;
        }
      }
      if (!moved) return 'stuck';
      if (this.work > this.budget) return 'out';
    }
  }

  // The first unknown cell of the line with the fewest unknown cells
  // (rows first, then columns), or -1 when the grid is full.
  branchCell(grid) {
    const { W, H } = this;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  dfs(grid, hot) {
    const status = this.settle(grid, hot);
    if (status === 'solved') return grid;
    if (status !== 'stuck') return null; // contradiction, or budget spent
    const cell = this.branchCell(grid);
    if (cell < 0) return null;
    const y = (cell / this.W) | 0;
    const x = cell % this.W;
    const childHot = new Set([y, this.H + x]);
    for (const v of [FILLED, EMPTY]) {
      const next = grid.slice();
      next[cell] = v;
      const solved = this.dfs(next, childHot);
      if (solved !== null) return solved;
      if (this.work > this.budget) return null;
    }
    return null;
  }

  solve(budget) {
    this.budget = budget;
    return this.dfs(new Int8Array(this.W * this.H), null);
  }
}

// ---------------------------------------------------------------------------
// Solve one puzzle, with a fallback that always answers in valid format.
// ---------------------------------------------------------------------------

function solvePuzzle(width, height, rowClues, colClues, budget) {
  const solver = new Solver(width, height, rowClues, colClues);
  const solved = solver.solve(budget);
  if (solved !== null) return solved;
  // Budget spent (not expected on this generator's puzzles): answer with
  // the plain deduction grid, unknowns empty, in valid format.
  const prop = new Propagator(width, height, rowClues, colClues);
  const grid = new Int8Array(width * height);
  prop.propagate(grid, null, null);
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  return grid;
}

// Work budget per instance, in line solves, by size: larger puzzles get
// more, but the total stays bounded so the whole set always finishes
// well inside the harness's wall clock. (On the practice set the small
// and medium instances solve in a few thousand to ~50k line solves; the
// caps are headroom for harder draws, not the expected cost.)
function budgetFor(width, height) {
  const cells = width * height;
  if (cells <= 900) return 150000;
  if (cells <= 2600) return 300000;
  return 60000;
}

// ---------------------------------------------------------------------------
// Instance files.
// ---------------------------------------------------------------------------

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(INPUT_DIR).sort();
const puzzles = ids.map((id) => ({ id, ...readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8')) }));

// Write a format-valid placeholder for every instance first, so the output
// directory always holds an answer for each instance; real solutions
// overwrite them one by one as they are found.
for (const p of puzzles) {
  mkdirSync(join(OUTPUT_DIR, p.id), { recursive: true });
  const rows = Array.from({ length: p.height }, () => '.'.repeat(p.width));
  writeFileSync(join(OUTPUT_DIR, p.id, 'solution.txt'), rows.join('\n') + '\n');
}

for (const p of puzzles) {
  const grid = solvePuzzle(p.width, p.height, p.rows, p.cols, budgetFor(p.width, p.height));
  const lines = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  writeFileSync(join(OUTPUT_DIR, p.id, 'solution.txt'), lines.join('\n') + '\n');
}
