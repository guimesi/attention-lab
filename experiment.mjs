// Reproduce the README experiment with the same model and settings as the browser.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { colors, infer, names, phrase } from './engine.mjs';

const model = JSON.parse(readFileSync(new URL('./weights.json', import.meta.url)));
const prompt = phrase(0, 1, 0, 1, 0);
const edits = [0, 5.5, 6, 12];
const percent = x => (100 * x).toFixed(1) + '%';
const prediction = p => p.indexOf(Math.max(...p));

// Match train.mjs. Both possible questions about a pair stay in the same split.
function* testCases() {
  for (const a of names.keys()) for (const b of names.keys()) {
    if (a === b) continue;
    for (const c of colors.keys()) for (const d of colors.keys()) {
      if (c === d || (13 * a + 7 * b + 3 * c + d) % 9 !== 0) continue;
      yield { words: phrase(a, b, c, d, 0), target: c, other: d };
      yield { words: phrase(a, b, c, d, 1), target: d, other: c };
    }
  }
}

const held = Array.from(testCases());
assert.equal(held.length, model.stats.held);
console.log(prompt.join(' ') + ' …');
console.log('The browser numbers layers, heads and positions from 1. The engine starts at 0.');

const results = edits.map(delta => {
  // Layer 1, head 1. The last "wears" attends to the second name.
  const shift = { layer: 0, head: 0, row: 7, col: 3, delta };
  const { layers, p } = infer(model, prompt, { shift });
  const cell = layers[0].heads[0].a[shift.row * prompt.length + shift.col];
  let correct = 0, otherColor = 0;
  for (const { words, target, other } of held) {
    const guess = prediction(infer(model, words, { shift }).p);
    if (guess === target) correct++;
    if (guess === other) otherColor++;
  }
  if (delta === 0) assert.equal(correct, held.length - model.stats.testErrors);
  return {
    delta, 'attention to Leo': percent(cell), 'P(blue)': percent(p[0]),
    'P(green)': percent(p[1]), predicted: colors[prediction(p)],
    correct, otherColor, absentColor: held.length - correct - otherColor
  };
});

console.log('The last three columns count outcomes across all %d held-out prompts.', held.length);
console.table(results);
