// make.fun entry: "Build the best nonogram solver" (nonogram-solver-01-run-20261202).
// Reads every instance under $MAKEFUN_INPUT_DIR/<id>/puzzle.txt and writes
// $MAKEFUN_OUTPUT_DIR/<id>/solution.txt. Instances are solved smallest first under one
// shared work budget (counts of line analyses and guesses, never wall-clock time), with a
// per-instance cap so one hard puzzle cannot starve the rest; a puzzle the search does
// not finish still gets a well-formed answer from its partial grid. Every decision is a
// function of the input alone, so two runs on the same set write the same bytes.
import { readFileSync, writeFileSync, mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { readPuzzle, gridText, solvePuzzle } from './solver.mjs';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// One shared budget across the set, sized to finish well inside the run's time limit on
// one CPU: line analyses dominate the cost (tens of microseconds each on the big lines).
const TOTAL_LINES = 700_000;
const TOTAL_NODES = 60_000;

function perInstanceCap(remaining, left, cells) {
  const fair = Math.floor((remaining / left) * 1.5);
  const ceiling = cells >= 3600 ? 160_000 : cells >= 1500 ? 120_000 : 30_000;
  return Math.max(20_000, Math.min(remaining, fair, ceiling));
}

function blankText(text) {
  // A well-formed answer of last resort: the header's width and height, all cells empty.
  const [width, height] = text.trim().split('\n')[0].trim().split(/\s+/).map(Number);
  return ('.'.repeat(width) + '\n').repeat(height);
}

function main() {
  const ids = readdirSync(INPUT_DIR, { withFileTypes: true })
    .filter((e) => e.isDirectory())
    .map((e) => e.name)
    .sort();
  const jobs = [];
  for (const id of ids) {
    const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    const puzzle = readPuzzle(text);
    jobs.push({ id, text, puzzle, cells: puzzle.width * puzzle.height });
  }
  jobs.sort((a, b) => a.cells - b.cells || (a.id < b.id ? -1 : 1));

  const budget = { lines: 0, lineCap: TOTAL_LINES, nodes: 0, nodeCap: TOTAL_NODES };
  for (let k = 0; k < jobs.length; k++) {
    const { id, text, puzzle } = jobs[k];
    const left = jobs.length - k;
    const sub = {
      lines: 0,
      lineCap: perInstanceCap(budget.lineCap - budget.lines, left, jobs[k].cells),
      nodes: 0,
      nodeCap: Math.max(2_000, Math.min(budget.nodeCap - budget.nodes, 20_000)),
    };
    let out;
    try {
      const { grid } = solvePuzzle(puzzle, sub);
      out = gridText(puzzle, grid); // UNKNOWN cells are written '.', a valid if scoreless answer
    } catch {
      out = blankText(text);
    }
    budget.lines += sub.lines;
    budget.nodes += sub.nodes;
    const dir = join(OUTPUT_DIR, id);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'solution.txt'), out);
  }
}

main();
