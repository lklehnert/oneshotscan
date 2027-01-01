import assert from 'node:assert/strict';
import test from 'node:test';
import { empty, update } from '../pages.ts';

test('append batches in capture order, move and delete the selected page', () => {
  let doc = update(empty, { type: 'add', pages: ['a', 'b'] });
  doc = update(doc, { type: 'add', pages: ['c', 'd'] });
  assert.deepEqual(doc, { pages: ['a', 'b', 'c', 'd'], current: 2 });
  doc = update(doc, { type: 'move', by: -1 });
  assert.deepEqual(doc, { pages: ['a', 'c', 'b', 'd'], current: 1 });
  doc = update(doc, { type: 'remove' });
  assert.deepEqual(doc, { pages: ['a', 'b', 'd'], current: 1 });
  assert.equal(update(doc, { type: 'reset' }), empty);
});

test('keep export on cancel and navigation, invalidate after edits', () => {
  const doc = { pages: ['a', 'b'], current: 0, pdf: 'scan.pdf' };
  assert.equal(update(doc, { type: 'add', pages: [] }), doc);
  assert.equal(update(doc, { type: 'move', by: -1 }), doc);
  const last = update(doc, { type: 'select', index: 1 });
  assert.equal(last.pdf, doc.pdf);
  assert.equal(update(last, { type: 'move', by: -1 }).pdf, undefined);
  assert.equal(update(last, { type: 'add', pages: ['c'] }).pdf, undefined);
  const first = update(last, { type: 'remove' });
  assert.deepEqual(first, { pages: ['a'], current: 0 });
  assert.equal(update(first, { type: 'remove' }), empty);
});
