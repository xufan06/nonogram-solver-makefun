// A nonogram solver: exact line propagation by prefix/suffix dynamic programming over block
// placements, then depth-first search with incremental propagation at every node.
// Propagation uses a boolean form of the DP (can each cell be filled / emptied at all);
// the counting form runs once per search node on the branching line, to order its guesses
// and to branch over the whole line when it has few placements left. All budgets are
// counts of work (line analyses, guesses), never wall-clock time, and every tie is broken
// by position, so two runs of the program on the same input write the same bytes.

export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

/** puzzle.txt's form: "<width> <height>", then one clue line a row, then one a column; "0" is an empty clue. */
export function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

/** solution.txt's text for a grid: one line a row, '#' filled and '.' otherwise, newline after the last row. */
export function gridText(puzzle, grid) {
  const { width, height } = puzzle;
  const out = [];
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) row += grid[y * width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const CAP = 1e12; // placement counts are capped here; only their ratios and zeros matter

// Scratch tables for one line analysis, sized once for the largest line this program meets.
const MAXN = 256;
const MAXM = 128;
const prefC = new Float64Array((MAXN + 1) * (MAXM + 1));
const suffC = new Float64Array((MAXN + 1) * (MAXM + 1));
const prefB = new Uint8Array((MAXN + 1) * (MAXM + 1));
const suffB = new Uint8Array((MAXN + 1) * (MAXM + 1));
const psF = new Int32Array(MAXN + 1);
const psE = new Int32Array(MAXN + 1);
const lineStates = new Int8Array(MAXN);
const fillWays = new Float64Array(MAXN);
const emptyWays = new Float64Array(MAXN);
const canFill = new Uint8Array(MAXN);
const canEmpty = new Uint8Array(MAXN);
const diff = new Int32Array(MAXN + 2);

/**
 * Analyse one line, counting: states[0..n) are UNKNOWN/FILLED/EMPTY, clue the block lengths.
 * Fills fillWays/emptyWays (indices 0..n) with the capped number of placements of the clue
 * that leave each cell filled / empty, over all placements consistent with the known cells.
 * Returns the total number of placements (0 means the line contradicts its known cells).
 */
function analyseLine(states, clue, n) {
  const m = clue.length;
  const W = m + 1; // row stride of the (n+1) x (m+1) tables
  psF[0] = 0;
  psE[0] = 0;
  for (let i = 0; i < n; i++) {
    psF[i + 1] = psF[i] + (states[i] === FILLED ? 1 : 0);
    psE[i + 1] = psE[i] + (states[i] === EMPTY ? 1 : 0);
  }
  const fits = (s, len) => psE[s + len] - psE[s] === 0; // no known-empty cell inside [s, s+len)

  // prefC[i][j]: ways to place the first j blocks inside the first i cells.
  for (let j = 0; j <= m; j++) prefC[j] = j === 0 ? 1 : 0; // i = 0 row
  for (let i = 1; i <= n; i++) {
    const base = i * W;
    const up = (i - 1) * W;
    prefC[base] = psF[i] === 0 ? 1 : 0; // j = 0: the prefix is all empty
    const cellFree = states[i - 1] !== FILLED;
    for (let j = 1; j <= m; j++) {
      let ways = cellFree ? prefC[up + j] : 0; // cell i-1 left empty
      const len = clue[j - 1];
      const s = i - len; // block j-1 ends at cell i-1
      if (s >= 0 && fits(s, len)) {
        const left = s === 0 ? prefC[j - 1] : states[s - 1] !== FILLED ? prefC[(s - 1) * W + (j - 1)] : 0;
        ways += left;
      }
      prefC[base + j] = ways > CAP ? CAP : ways;
    }
  }

  // suffC[i][j]: ways to place blocks j..m-1 inside cells i..n-1.
  for (let j = 0; j <= m; j++) suffC[n * W + j] = j === m ? 1 : 0; // i = n row
  for (let i = n - 1; i >= 0; i--) {
    const base = i * W;
    const down = (i + 1) * W;
    suffC[base + m] = psF[n] - psF[i] === 0 ? 1 : 0; // j = m: the suffix is all empty
    const cellFree = states[i] !== FILLED;
    for (let j = m - 1; j >= 0; j--) {
      let ways = cellFree ? suffC[down + j] : 0; // cell i left empty
      const len = clue[j];
      const e = i + len; // block j starts at cell i, ends at cell e-1
      if (e <= n && fits(i, len)) {
        const right = e === n ? suffC[n * W + (j + 1)] : states[e] !== FILLED ? suffC[(e + 1) * W + (j + 1)] : 0;
        ways += right;
      }
      suffC[base + j] = ways > CAP ? CAP : ways;
    }
  }

  const total = prefC[n * W + m];
  fillWays.fill(0, 0, n);
  emptyWays.fill(0, 0, n);
  if (total === 0) return 0;

  // Placements of each block: combine the prefix ways before it with the suffix ways after it.
  for (let j = 0; j < m; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      if (!fits(s, len)) continue;
      const left = s === 0 ? prefC[j] : states[s - 1] !== FILLED ? prefC[(s - 1) * W + j] : 0;
      if (left === 0) continue;
      const e = s + len;
      const right = e === n ? suffC[n * W + (j + 1)] : states[e] !== FILLED ? suffC[(e + 1) * W + (j + 1)] : 0;
      if (right === 0) continue;
      const ways = Math.min(CAP, left * right);
      for (let i = s; i < e; i++) fillWays[i] = Math.min(CAP, fillWays[i] + ways);
    }
  }
  // Ways each cell stays empty: split the clue at the cell.
  for (let i = 0; i < n; i++) {
    if (states[i] === FILLED) continue;
    let ways = 0;
    const rowBase = i * W;
    const nextBase = (i + 1) * W;
    for (let j = 0; j <= m; j++) {
      const a = prefC[rowBase + j];
      if (a === 0) continue;
      const b = suffC[nextBase + j];
      if (b === 0) continue;
      ways += a * b;
      if (ways > CAP) {
        ways = CAP;
        break;
      }
    }
    emptyWays[i] = ways;
  }
  return total;
}

/**
 * The boolean form of the same DP, for propagation: fills canFill/canEmpty (indices 0..n)
 * with whether any placement consistent with the known cells leaves the cell filled / empty.
 * Returns false when no placement fits the line at all.
 */
function analyseBool(states, clue, n) {
  const m = clue.length;
  const W = m + 1;
  psF[0] = 0;
  psE[0] = 0;
  for (let i = 0; i < n; i++) {
    psF[i + 1] = psF[i] + (states[i] === FILLED ? 1 : 0);
    psE[i + 1] = psE[i] + (states[i] === EMPTY ? 1 : 0);
  }
  const fits = (s, len) => psE[s + len] - psE[s] === 0;

  for (let j = 0; j <= m; j++) prefB[j] = j === 0 ? 1 : 0;
  for (let i = 1; i <= n; i++) {
    const base = i * W;
    const up = (i - 1) * W;
    prefB[base] = psF[i] === 0 ? 1 : 0;
    const cellFree = states[i - 1] !== FILLED;
    for (let j = 1; j <= m; j++) {
      let ok = cellFree && prefB[up + j] === 1;
      if (!ok) {
        const len = clue[j - 1];
        const s = i - len;
        if (s >= 0 && fits(s, len)) {
          ok = s === 0 ? prefB[j - 1] === 1 : states[s - 1] !== FILLED && prefB[(s - 1) * W + (j - 1)] === 1;
        }
      }
      prefB[base + j] = ok ? 1 : 0;
    }
  }
  for (let j = 0; j <= m; j++) suffB[n * W + j] = j === m ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * W;
    const down = (i + 1) * W;
    suffB[base + m] = psF[n] - psF[i] === 0 ? 1 : 0;
    const cellFree = states[i] !== FILLED;
    for (let j = m - 1; j >= 0; j--) {
      let ok = cellFree && suffB[down + j] === 1;
      if (!ok) {
        const len = clue[j];
        const e = i + len;
        if (e <= n && fits(i, len)) {
          ok = e === n ? suffB[n * W + (j + 1)] === 1 : states[e] !== FILLED && suffB[(e + 1) * W + (j + 1)] === 1;
        }
      }
      suffB[base + j] = ok ? 1 : 0;
    }
  }
  if (prefB[n * W + m] === 0) {
    canFill.fill(0, 0, n);
    canEmpty.fill(0, 0, n);
    return false;
  }

  diff.fill(0, 0, n + 1);
  for (let j = 0; j < m; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      if (!fits(s, len)) continue;
      const left = s === 0 ? prefB[j] : states[s - 1] !== FILLED && prefB[(s - 1) * W + j] === 1;
      if (!left) continue;
      const e = s + len;
      const right = e === n ? suffB[n * W + (j + 1)] === 1 : states[e] !== FILLED && suffB[(e + 1) * W + (j + 1)] === 1;
      if (!right) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let cover = 0;
  for (let i = 0; i < n; i++) {
    cover += diff[i];
    canFill[i] = cover > 0 ? 1 : 0;
  }
  for (let i = 0; i < n; i++) {
    if (states[i] === FILLED) {
      canEmpty[i] = 0;
      continue;
    }
    let ok = 0;
    const rowBase = i * W;
    const nextBase = (i + 1) * W;
    for (let j = 0; j <= m; j++) {
      if (prefB[rowBase + j] === 1 && suffB[nextBase + j] === 1) {
        ok = 1;
        break;
      }
    }
    canEmpty[i] = ok;
  }
  return true;
}

/**
 * Line-solve to a fixed point on grid (mutated), starting from the seeded dirty lines
 * (seedAll, or the single row seedY and column seedX a guess just touched: the rest of the
 * grid is already at a fixed point). budget.lines counts analyses against budget.lineCap;
 * running out reports 'stuck' with the grid consistent but partial, so a valid answer can
 * still be written. Returns 'solved' | 'stuck' | 'contradiction'.
 */
function propagate(puzzle, grid, budget, seedAll, seedY, seedX) {
  const { width, height, rows, cols } = puzzle;
  const rowIn = new Uint8Array(height);
  const colIn = new Uint8Array(width);
  const rowQ = [];
  const colQ = [];
  if (seedAll) {
    for (let y = height - 1; y >= 0; y--) {
      rowQ.push(y);
      rowIn[y] = 1;
    }
    for (let x = width - 1; x >= 0; x--) {
      colQ.push(x);
      colIn[x] = 1;
    }
  } else {
    rowQ.push(seedY);
    rowIn[seedY] = 1;
    colQ.push(seedX);
    colIn[seedX] = 1;
  }
  let unknowns = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns++;

  while (rowQ.length > 0 || colQ.length > 0) {
    if (budget.lines >= budget.lineCap) return unknowns === 0 ? 'solved' : 'stuck';
    let isRow;
    let idx;
    if (rowQ.length > 0) {
      idx = rowQ.pop();
      rowIn[idx] = 0;
      isRow = true;
    } else {
      idx = colQ.pop();
      colIn[idx] = 0;
      isRow = false;
    }
    const n = isRow ? width : height;
    const clue = isRow ? rows[idx] : cols[idx];
    if (isRow) {
      const off = idx * width;
      for (let i = 0; i < n; i++) lineStates[i] = grid[off + i];
    } else {
      for (let i = 0; i < n; i++) lineStates[i] = grid[i * width + idx];
    }
    budget.lines++;
    if (!analyseBool(lineStates, clue, n)) return 'contradiction';
    for (let i = 0; i < n; i++) {
      const cur = lineStates[i];
      if (cur !== UNKNOWN) continue;
      let v = UNKNOWN;
      if (canFill[i] === 0 && canEmpty[i] === 1) v = EMPTY;
      else if (canEmpty[i] === 0 && canFill[i] === 1) v = FILLED;
      if (v === UNKNOWN) continue;
      if (isRow) {
        grid[idx * width + i] = v;
        if (colIn[i] === 0) {
          colIn[i] = 1;
          colQ.push(i);
        }
      } else {
        grid[i * width + idx] = v;
        if (rowIn[i] === 0) {
          rowIn[i] = 1;
          rowQ.push(i);
        }
      }
      unknowns--;
    }
  }
  return unknowns === 0 ? 'solved' : 'stuck';
}

/** The line (row or column) with the fewest unknown cells. At a stuck fixed point every
 * line with an unknown cell has at least two placements, so this is the tightest line. */
function mostConstrainedLine(puzzle, grid) {
  const { width, height } = puzzle;
  let best = null;
  for (let y = 0; y < height; y++) {
    const off = y * width;
    let count = 0;
    for (let x = 0; x < width; x++) if (grid[off + x] === UNKNOWN) count++;
    if (count > 0 && (best === null || count < best.count)) best = { isRow: true, idx: y, count };
  }
  for (let x = 0; x < width; x++) {
    let count = 0;
    for (let y = 0; y < height; y++) if (grid[y * width + x] === UNKNOWN) count++;
    if (count > 0 && (best === null || count < best.count)) best = { isRow: false, idx: x, count };
  }
  return best;
}

/** Up to `limit` placements of one line, each an Int8Array of the line's cells (FILLED/EMPTY). */
function enumeratePlacements(states, clue, n, limit) {
  const out = [];
  const cur = new Int8Array(n).fill(EMPTY);
  const m = clue.length;
  const suffixFilled = new Uint8Array(n + 1);
  for (let i = n - 1; i >= 0; i--) suffixFilled[i] = suffixFilled[i + 1] | (states[i] === FILLED ? 1 : 0);
  const place = (pos, j) => {
    if (out.length >= limit) return;
    if (j === m) {
      if (suffixFilled[pos]) return; // a known-filled cell would be left empty
      out.push(cur.slice(0, n));
      return;
    }
    const len = clue[j];
    for (let s = pos; s + len <= n; s++) {
      // the gap cells pos..s-1 stay empty: none may be known-filled, and stop once one is
      if (s > pos && states[s - 1] === FILLED) break;
      let fitsLine = true;
      for (let i = s; i < s + len; i++)
        if (states[i] === EMPTY) {
          fitsLine = false;
          break;
        }
      if (!fitsLine) continue; // a later start may move the block past that empty cell
      const e = s + len;
      if (e < n && states[e] === FILLED) continue; // the separator after the block must not be filled
      for (let i = s; i < e; i++) cur[i] = FILLED;
      place(e === n ? n : e + 1, j + 1);
      for (let i = s; i < e; i++) cur[i] = EMPTY;
      if (out.length >= limit) return;
    }
  };
  place(0, 0);
  return out;
}

/**
 * Solve one puzzle within a deterministic work budget: budget = {lines, lineCap, nodes,
 * nodeCap} counts line analyses and guesses. Returns {grid, solved}; an unsolved grid keeps
 * its unknown cells UNKNOWN (the caller writes them empty: a valid answer worth nothing).
 */
export function solvePuzzle(puzzle, budget) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const first = propagate(puzzle, grid, budget, true, -1, -1);
  if (first === 'solved') return { grid, solved: true };
  if (first === 'contradiction') return { grid, solved: false }; // cannot happen: a drawn puzzle has a solution
  const solved = search(puzzle, grid, budget);
  return solved ? { grid: solved, solved: true } : { grid, solved: false };
}

const LINE_BRANCH_LIMIT = 24; // branch over a whole line when it has at most this many placements

function search(puzzle, grid, budget) {
  if (budget.nodes >= budget.nodeCap || budget.lines >= budget.lineCap) return null;
  const line = mostConstrainedLine(puzzle, grid);
  if (line === null) return null;
  const { width, height, rows, cols } = puzzle;
  const n = line.isRow ? width : height;
  const clue = line.isRow ? rows[line.idx] : cols[line.idx];
  if (line.isRow) {
    const off = line.idx * width;
    for (let i = 0; i < n; i++) lineStates[i] = grid[off + i];
  } else {
    for (let i = 0; i < n; i++) lineStates[i] = grid[i * width + line.idx];
  }
  budget.lines++;
  const total = analyseLine(lineStates, clue, n);
  if (total === 0) return null;

  if (total <= LINE_BRANCH_LIMIT) {
    // Branch over the line's whole placements: each one settles the entire line at once.
    const placements = enumeratePlacements(lineStates, clue, n, LINE_BRANCH_LIMIT);
    for (const placement of placements) {
      if (budget.nodes >= budget.nodeCap || budget.lines >= budget.lineCap) return null;
      budget.nodes++;
      const trial = grid.slice();
      if (line.isRow) {
        const off = line.idx * width;
        for (let i = 0; i < n; i++) trial[off + i] = placement[i];
      } else {
        for (let i = 0; i < n; i++) trial[i * width + line.idx] = placement[i];
      }
      // A whole line changed: reseed propagation with every line (unchanged lines analyse
      // once and stop the cascade no further).
      const r = propagate(puzzle, trial, budget, true, -1, -1);
      if (r === 'solved') return trial;
      if (r === 'stuck') {
        const deep = search(puzzle, trial, budget);
        if (deep !== null) return deep;
      }
    }
    return null;
  }

  // Otherwise guess the most balanced unknown cell of that line, likelier value first.
  let bestI = -1;
  let bestScore = -1;
  let bestFilledFirst = true;
  for (let i = 0; i < n; i++) {
    if (lineStates[i] !== UNKNOWN) continue;
    const fw = fillWays[i];
    const ew = emptyWays[i];
    const tot = fw + ew;
    if (tot === 0) continue;
    const p = fw / tot;
    const score = 1 - Math.abs(2 * p - 1);
    if (score > bestScore) {
      bestScore = score;
      bestI = i;
      bestFilledFirst = p >= 0.5;
    }
  }
  if (bestI < 0) return null;
  const cell = line.isRow ? line.idx * width + bestI : bestI * width + line.idx;
  const seedY = line.isRow ? line.idx : bestI;
  const seedX = line.isRow ? bestI : line.idx;
  const order = bestFilledFirst ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    if (budget.nodes >= budget.nodeCap || budget.lines >= budget.lineCap) return null;
    budget.nodes++;
    const trial = grid.slice();
    trial[cell] = v;
    const r = propagate(puzzle, trial, budget, false, seedY, seedX);
    if (r === 'solved') return trial;
    if (r === 'stuck') {
      const deep = search(puzzle, trial, budget);
      if (deep !== null) return deep;
    }
  }
  return null;
}

export { analyseLine as __analyseLine, fillWays as __fillWays, emptyWays as __emptyWays, analyseBool as __analyseBool, canFill as __canFill, canEmpty as __canEmpty };
