// Nonogram solver — my own implementation, written for the
// nonogram-solver-01-run-20261202 bounty.
//
// Architecture (the classical serious-solver pipeline, implemented from scratch):
//   1. A dynamic-programming line solver, O(k * n) per line, that finds every cell
//      forced by one row/column clue set (a cell is forced when it has the same
//      value in every placement of the clue that is still consistent with the
//      cells already known). This is the complete line solver: no placement is
//      missed, so a contradiction is detected exactly.
//   2. Propagation over a dirty-line queue: only lines that changed get re-solved.
//   3. Line-solution caching, keyed by (clue, line state), so the search and the
//      probing re-use work instead of redoing it.
//   4. Light fully-probing: before branching, each candidate cell is tried both
//      ways; a value that contradicts fixes the other one, and the number of
//      cells each trial determines orders the branch.
//   5. Depth-first backtracking, branching on the most-constrained line's first
//      unknown cell, stopping at the FIRST valid grid (any grid that satisfies
//      every clue counts; uniqueness is never required).
//   6. Determinism: the search is budgeted by DFS node count, never by the wall
//      clock, so two executions write identical bytes. Small puzzles are solved
//      first so their points are banked before the big ones get their share.
//
// Only Node built-ins are used; nothing is read except /input (or
// MAKEFUN_INPUT_DIR) and nothing is written except /output (or
// MAKEFUN_OUTPUT_DIR).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const DEBUG = process.env.NONO_DEBUG === '1';

type Clue = number[];

interface Puzzle {
  id: string;
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

// ---------------------------------------------------------------------------
// Line solver: DP over block placements.
//
// pre[i][p] = blocks 0..i-1 fit in the first p cells (cells [0, p)).
// suf[i][p] = blocks i..k-1 fit in cells [p, n).
// Both tables are filled in O(k * n). From them:
//   - a cell p is possibly filled when some block j has a valid start s with
//     s <= p <= s + b_j - 1 (valid = blocks before j fit with a separator,
//     blocks after j fit with a separator, block cells all fillable);
//   - a cell p is possibly empty when some j has blocks 0..j-1 fitting in
//     [0, p) and blocks j..k-1 fitting in [p+1, n).
// A cell forced in only one direction is determined; a cell forced in neither
// means the line has no valid placement at all (contradiction).
// ---------------------------------------------------------------------------
class LineSolver {
  private pre: Uint8Array;
  private suf: Uint8Array;
  private filledPref: Uint16Array;
  private emptyPref: Uint16Array;
  private diff: Int32Array;
  private possF: Uint8Array;
  private possE: Uint8Array;
  constructor(maxK: number, maxN: number) {
    const w = maxN + 1;
    this.pre = new Uint8Array((maxK + 1) * w);
    this.suf = new Uint8Array((maxK + 1) * w);
    this.filledPref = new Uint16Array(maxN + 1);
    this.emptyPref = new Uint16Array(maxN + 1);
    this.diff = new Int32Array(maxN + 1);
    this.possF = new Uint8Array(maxN);
    this.possE = new Uint8Array(maxN);
  }

  // Solves one line. `state` holds the line's n cells (UNKNOWN/FILLED/EMPTY).
  // On success fills `forced` (0 = no new information, FILLED/EMPTY = forced)
  // for the unknown cells and returns true. Returns false on contradiction.
  solve(clues: Clue, state: Int8Array, n: number, forced: Int8Array): boolean {
    const k = clues.length;
    const w = n + 1;
    const pre = this.pre;
    const suf = this.suf;

    // Prefix counts of filled / empty cells.
    const fp = this.filledPref;
    const ep = this.emptyPref;
    fp[0] = 0;
    ep[0] = 0;
    for (let i = 0; i < n; i++) {
      fp[i + 1] = fp[i] + (state[i] === FILLED ? 1 : 0);
      ep[i + 1] = ep[i] + (state[i] === EMPTY ? 1 : 0);
    }
    const fillable = (a: number, b: number) => ep[b] - ep[a] === 0; // [a, b) all fillable
    const noFilled = (a: number, b: number) => fp[b] - fp[a] === 0; // [a, b) has no filled cell

    // pre[i][p]: blocks 0..i-1 fit in the first p cells.
    for (let p = 0; p <= n; p++) pre[p] = noFilled(0, p) ? 1 : 0;
    for (let i = 1; i <= k; i++) {
      const b = clues[i - 1];
      const row = i * w;
      const prev = (i - 1) * w;
      pre[row] = 0; // p = 0: i blocks cannot fit in zero cells
      for (let p = 1; p <= n; p++) {
        let v = 0;
        // Case A: cell p-1 is empty, blocks fit in the first p-1 cells.
        if (state[p - 1] !== FILLED && pre[row + p - 1]) v = 1;
        // Case B: block i-1 ends at p-1, occupying [s, p).
        if (!v) {
          const s = p - b;
          if (s >= 0 && fillable(s, p)) {
            if (s === 0) {
              if (i === 1) v = 1;
            } else if (state[s - 1] !== FILLED && pre[prev + s - 1]) {
              v = 1;
            }
          }
        }
        pre[row + p] = v;
      }
    }
    if (!pre[k * w + n]) return false; // no valid placement at all

    // suf[i][p]: blocks i..k-1 fit in cells [p, n).
    for (let p = 0; p <= n; p++) suf[k * w + p] = noFilled(p, n) ? 1 : 0;
    for (let i = k - 1; i >= 0; i--) {
      const b = clues[i];
      const row = i * w;
      const next = (i + 1) * w;
      suf[row + n] = 0; // p = n: blocks i.. remain, no cells left
      for (let p = n - 1; p >= 0; p--) {
        let v = 0;
        // Case A: cell p is empty, blocks i.. fit from p+1 on.
        if (state[p] !== FILLED && suf[row + p + 1]) v = 1;
        // Case B: block i starts at p, occupying [p, e].
        if (!v) {
          const e = p + b - 1;
          if (e < n && fillable(p, e + 1)) {
            if (e === n - 1) {
              if (i === k - 1) v = 1;
            } else if (state[e + 1] !== FILLED && suf[next + e + 2]) {
              v = 1;
            }
          }
        }
        suf[row + p] = v;
      }
    }

    // Possibly-filled: for every block, mark the cells its valid starts cover.
    const diff = this.diff;
    diff.fill(0, 0, n + 1);
    for (let j = 0; j < k; j++) {
      const b = clues[j];
      for (let s = 0; s + b <= n; s++) {
        const e = s + b - 1;
        if (!fillable(s, e + 1)) continue;
        // Blocks before j must fit in [0, s), with cell s-1 the separator.
        let ok: boolean;
        if (s === 0) ok = j === 0;
        else ok = state[s - 1] !== FILLED && pre[j * w + s - 1] === 1;
        if (!ok) continue;
        // Blocks after j must fit in [e+1, n), with cell e+1 the separator.
        if (e === n - 1) ok = j === k - 1;
        else ok = state[e + 1] !== FILLED && suf[(j + 1) * w + e + 2] === 1;
        if (!ok) continue;
        diff[s]++;
        diff[e + 1]--;
      }
    }
    const possF = this.possF;
    let run = 0;
    for (let p = 0; p < n; p++) {
      run += diff[p];
      possF[p] = run > 0 ? 1 : 0;
    }

    // Possibly-empty: some j has blocks 0..j-1 in [0, p) and j.. in [p+1, n).
    const possE = this.possE;
    for (let p = 0; p < n; p++) {
      let v = 0;
      for (let j = 0; j <= k; j++) {
        if (pre[j * w + p] && suf[j * w + p + 1]) {
          v = 1;
          break;
        }
      }
      possE[p] = v;
    }

    for (let p = 0; p < n; p++) {
      if (state[p] !== UNKNOWN) {
        forced[p] = 0;
        continue;
      }
      const f = possF[p];
      const e = possE[p];
      if (f && !e) forced[p] = FILLED;
      else if (!f && e) forced[p] = EMPTY;
      else if (!f && !e) return false; // no placement covers this cell either way
      else forced[p] = 0;
    }
    return true;
  }

}

// ---------------------------------------------------------------------------
// Per-puzzle solver: propagation + probing + DFS.
// ---------------------------------------------------------------------------
type PropStatus = 'solved' | 'stuck' | 'contradiction';

class PuzzleSolver {
  private W: number;
  private H: number;
  private rowClues: Clue[];
  private colClues: Clue[];
  private rowClueKey: string[];
  private colClueKey: string[];
  private line: LineSolver;
  private lineState: Int8Array;
  private forced: Int8Array;
  // Grid cell indices newly determined by the last line solve.
  private touched: Int32Array;
  private touchedCount = 0;
  private cache = new Map<string, { contradiction: boolean; forced: Int8Array }>();
  private nodes = 0;
  private nodeBudget: number;

  constructor(puzzle: Puzzle, nodeBudget: number) {
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.rowClues = puzzle.rows;
    this.colClues = puzzle.cols;
    this.rowClueKey = puzzle.rows.map((c) => c.join(','));
    this.colClueKey = puzzle.cols.map((c) => c.join(','));
    const maxK = Math.max(
      0,
      ...puzzle.rows.map((c) => c.length),
      ...puzzle.cols.map((c) => c.length),
    );
    const maxN = Math.max(puzzle.width, puzzle.height);
    this.line = new LineSolver(maxK, maxN);
    this.lineState = new Int8Array(maxN);
    this.forced = new Int8Array(maxN);
    this.touched = new Int32Array(puzzle.width * puzzle.height);
    this.nodeBudget = nodeBudget;
  }

  // Line-solve with caching. `isRow` picks the row/column clue set; the line's
  // cells are read from `grid` into scratch, forced cells are written back.
  // Returns 'contradiction', or the number of cells it newly determined;
  // the determined cells' grid indices land in `this.touched`.
  private solveLineInto(
    grid: Int8Array,
    isRow: boolean,
    idx: number,
  ): number | 'contradiction' {
    const W = this.W;
    const H = this.H;
    const n = isRow ? W : H;
    const clues = isRow ? this.rowClues[idx] : this.colClues[idx];
    const state = this.lineState;
    if (isRow) {
      const base = idx * W;
      for (let x = 0; x < n; x++) state[x] = grid[base + x];
    } else {
      for (let y = 0; y < n; y++) state[y] = grid[y * W + idx];
    }
    const key =
      (isRow ? this.rowClueKey[idx] : this.colClueKey[idx]) +
      '|' +
      stateString(state, n);
    const hit = this.cache.get(key);
    const forced = this.forced;
    if (hit) {
      if (hit.contradiction) return 'contradiction';
      forced.set(hit.forced.subarray(0, n));
    } else {
      const ok = this.line.solve(clues, state, n, forced);
      if (this.cache.size > 100000) this.cache.clear();
      this.cache.set(key, {
        contradiction: !ok,
        forced: forced.slice(0, n),
      });
      if (!ok) return 'contradiction';
    }
    let determined = 0;
    if (isRow) {
      const base = idx * W;
      for (let x = 0; x < n; x++) {
        if (state[x] === UNKNOWN && forced[x] !== 0) {
          grid[base + x] = forced[x];
          this.touched[determined++] = base + x;
        }
      }
    } else {
      for (let y = 0; y < n; y++) {
        if (state[y] === UNKNOWN && forced[y] !== 0) {
          grid[y * W + idx] = forced[y];
          this.touched[determined++] = y * W + idx;
        }
      }
    }
    this.touchedCount = determined;
    return determined;
  }

  // Propagates `grid` to a fixed point. `seed` lists the lines to start from
  // (line id: 0..H-1 rows, H..H+W-1 columns); seed 'all' starts from every line.
  // Returns the status and how many cells this call determined.
  private propagate(
    grid: Int8Array,
    seed: 'all' | number[],
  ): { status: PropStatus; determined: number } {
    const W = this.W;
    const H = this.H;
    const total = H + W;
    const queue: number[] = [];
    const inQueue = new Uint8Array(total);
    const push = (id: number) => {
      if (!inQueue[id]) {
        inQueue[id] = 1;
        queue.push(id);
      }
    };
    if (seed === 'all') {
      for (let i = 0; i < total; i++) push(i);
    } else {
      for (const id of seed) push(id);
    }
    let determined = 0;
    let head = 0;
    while (head < queue.length) {
      const id = queue[head++];
      inQueue[id] = 0;
      const isRow = id < H;
      const idx = isRow ? id : id - H;
      const before = this.solveLineInto(grid, isRow, idx);
      if (before === 'contradiction') return { status: 'contradiction', determined };
      if (before === 0) continue;
      determined += before;
      // Only the cells this solve just determined dirty their crossing lines.
      for (let t = 0; t < this.touchedCount; t++) {
        const cell = this.touched[t];
        if (isRow) push(H + (cell % W));
        else push(Math.floor(cell / W));
      }
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) return { status: 'stuck', determined };
    }
    return { status: 'solved', determined };
  }

  private pickBranchCell(grid: Int8Array): number {
    const W = this.W;
    const H = this.H;
    let bestLine = -1;
    let bestUnknown = Infinity;
    let bestIsRow = true;
    for (let y = 0; y < H; y++) {
      let u = 0;
      const base = y * W;
      for (let x = 0; x < W; x++) if (grid[base + x] === UNKNOWN) u++;
      if (u > 0 && u < bestUnknown) {
        bestUnknown = u;
        bestLine = y;
        bestIsRow = true;
      }
    }
    for (let x = 0; x < W; x++) {
      let u = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) u++;
      if (u > 0 && u < bestUnknown) {
        bestUnknown = u;
        bestLine = x;
        bestIsRow = false;
      }
    }
    if (bestIsRow) {
      const base = bestLine * W;
      for (let x = 0; x < W; x++) if (grid[base + x] === UNKNOWN) return base + x;
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + bestLine] === UNKNOWN) return y * W + bestLine;
    }
    return -1; // no unknown cell (should not happen when stuck)
  }

  // Tries one value for one cell on a copy and propagates. Returns the status
  // and how many cells the trial determined (beyond the trial cell itself).
  private probe(
    grid: Int8Array,
    cell: number,
    value: number,
  ): { status: PropStatus; determined: number } {
    const copy = grid.slice();
    copy[cell] = value;
    const y = Math.floor(cell / this.W);
    const x = cell % this.W;
    const r = this.propagate(copy, [y, this.H + x]);
    return { status: r.status, determined: r.determined };
  }

  // Root fully-probing, adaptive. Probe every unknown cell, both ways, in
  // row-major order, round after round: a value that contradicts fixes the
  // other one in the real grid, which can cascade. Rounds stop when one
  // forces few cells (the puzzle is not FP-responsive and further rounds are
  // wasted work) or when the probe budget is spent. Deterministic: fixed
  // order, no clock.
  private rootProbe(grid: Int8Array): void {
    const W = this.W;
    const H = this.H;
    let totalProbes = 0;
    const MAX_PROBES = 40000;
    const MAX_ROUNDS = 10;
    for (let round = 0; round < MAX_ROUNDS; round++) {
      let forcedThisRound = 0;
      let unknownBefore = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknownBefore++;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        if (totalProbes >= MAX_PROBES) return;
        totalProbes++;
        const rF = this.probe(grid, i, FILLED);
        if (rF.status === 'contradiction') {
          grid[i] = EMPTY;
          forcedThisRound++;
          this.propagate(grid, [Math.floor(i / W), H + (i % W)]);
          continue;
        }
        totalProbes++;
        const rE = this.probe(grid, i, EMPTY);
        if (rE.status === 'contradiction') {
          grid[i] = FILLED;
          forcedThisRound++;
          this.propagate(grid, [Math.floor(i / W), H + (i % W)]);
        }
      }
      if (DEBUG) console.error(`rootProbe round ${round}: forced=${forcedThisRound} probes=${totalProbes}`);
      // Stop when a round barely moves the puzzle: fewer than 10 cells, or
      // under 1% of the unknowns left. A puzzle whose probing only nibbles
      // (the 60-70 ones) is not going to cascade, so further rounds are
      // wasted work.
      if (forcedThisRound < 10 || forcedThisRound * 100 < unknownBefore) return;
    }
  }

  // Depth-first search. `grid` is the state with a guess already applied (or
  // the fresh grid at the root); `seed` is the lines to propagate first.
  // Returns the solved grid, or null when the node budget is spent or the
  // branch is exhausted.
  private dfs(grid: Int8Array, seed: 'all' | number[]): Int8Array | null {
    let current: Int8Array = grid;
    let currentSeed: 'all' | number[] = seed;
    for (;;) {
      this.nodes++;
      if (this.nodes > this.nodeBudget) return null;
      const r = this.propagate(current, currentSeed);
      if (r.status === 'contradiction') return null;
      if (r.status === 'solved') return current;
      const cell = this.pickBranchCell(current);
      if (cell < 0) return null;
      const cy = Math.floor(cell / this.W);
      const cx = cell % this.W;
      const rF = this.probe(current, cell, FILLED);
      const rE = this.probe(current, cell, EMPTY);
      if (rF.status === 'contradiction' && rE.status === 'contradiction') return null;
      if (rF.status === 'contradiction') {
        current[cell] = EMPTY;
        currentSeed = [cy, this.H + cx];
        continue;
      }
      if (rE.status === 'contradiction') {
        current[cell] = FILLED;
        currentSeed = [cy, this.H + cx];
        continue;
      }
      // Both values stay possible: branch, trying first the value whose
      // trial determined more cells (ties go to FILLED).
      const first = rF.determined >= rE.determined ? FILLED : EMPTY;
      const second = first === FILLED ? EMPTY : FILLED;
      for (const v of [first, second]) {
        const copy = current.slice();
        copy[cell] = v;
        const solved = this.dfs(copy, [cy, this.H + cx]);
        if (solved) return solved;
        if (this.nodes > this.nodeBudget) return null;
      }
      return null;
    }
  }

  solve(): { grid: Int8Array; solved: boolean; nodes: number } {
    const grid = new Int8Array(this.W * this.H);
    const first = this.propagate(grid, 'all');
    if (first.status === 'solved') {
      return { grid, solved: true, nodes: this.nodes };
    }
    if (first.status === 'contradiction') {
      return { grid, solved: false, nodes: this.nodes };
    }
    this.rootProbe(grid);
    const afterProbe = this.propagate(grid, 'all');
    if (afterProbe.status === 'solved') {
      return { grid, solved: true, nodes: this.nodes };
    }
    if (afterProbe.status === 'contradiction') {
      return { grid, solved: false, nodes: this.nodes };
    }
    const solved = this.dfs(grid, 'all');
    if (solved) return { grid: solved, solved: true, nodes: this.nodes };
    return { grid, solved: false, nodes: this.nodes };
  }
}

function stateString(state: Int8Array, n: number): string {
  let s = '';
  for (let i = 0; i < n; i++) s += state[i] === UNKNOWN ? '?' : state[i] === FILLED ? '#' : '.';
  return s;
}

// Node budget per puzzle, by area: small puzzles are cheap and bank points
// fast; big ones get the most work. Tuned so the whole set stays well inside
// the 60 s wall on the grader (see the grade-local runs).
function nodeBudgetFor(area: number): number {
  const override = process.env.NONO_BUDGET ? Number(process.env.NONO_BUDGET) : 0;
  if (override > 0) return override;
  if (area <= 900) return 5000;
  if (area <= 2500) return 20000;
  // The 60-70 puzzles are not solved by this search at any budget (1M nodes
  // fail on i007): a large budget only burns wall time, so keep it small.
  return 2000;
}

function readPuzzle(id: string, text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string) =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { id, width: width!, height: height!, rows, cols };
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles = ids.map((id) =>
    readPuzzle(id, readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
  );
  // Smallest first: their points are banked before the big ones take time.
  puzzles.sort((a, b) => a.width * a.height - b.width * b.height);
  for (const puzzle of puzzles) {
    const solver = new PuzzleSolver(puzzle, nodeBudgetFor(puzzle.width * puzzle.height));
    const { grid, solved, nodes } = solver.solve();
    if (DEBUG) {
      console.error(
        `${puzzle.id} ${puzzle.width}x${puzzle.height} area=${puzzle.width * puzzle.height} solved=${solved} nodes=${nodes}`,
      );
    }
    mkdirSync(join(O, puzzle.id), { recursive: true });
    writeFileSync(join(O, puzzle.id, 'solution.txt'), gridText(puzzle, grid));
  }
}

import { fileURLToPath } from 'node:url';

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  main();
}

// Exported for local testing (brute-force validation of the line solver).
export { LineSolver, PuzzleSolver };
