import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
function load(file, name) {
  const src = readFileSync(join(root, file), 'utf8');
  const start = src.indexOf(`export function ${name}`);
  let depth = 0, end = src.indexOf('{', start);
  for (let i = end; i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}' && --depth === 0) { end = i + 1; break; }
  }
  return new Function(`${src.slice(start, end).replace('export ', '')}; return ${name};`)();
}

test('circle is centred on the box and capped at 15% of frame width', () => {
  const circleFor = load('src/components/Evidence.js', 'circleFor');
  const c = circleFor([100, 100, 140, 160], 1280);
  assert.equal(c.cx, 120); assert.equal(c.cy, 130);
  assert.equal(c.r, 60 * 0.9 + 18);
  assert.equal(circleFor([0, 0, 1000, 1000], 1280).r, 0.15 * 1280);
});

test('timeline bars stay inside the chart and scale with score', () => {
  const geo = load('src/components/Timeline.js', 'timelineGeometry');
  const bars = geo([{ t: 1, score: 0.2 }, { t: 5, score: 0.9 }], 10, 600, 120);
  assert.equal(bars.length, 2);
  assert.ok(bars[1].h > bars[0].h);
  for (const b of bars) { assert.ok(b.y >= 0 && b.y + b.h <= 120.0001); }
});

test('api helpers build same-origin and websocket URLs', () => {
  const src = readFileSync(join(root, 'src/api.js'), 'utf8');
  const cleanBase = new Function(`${src.match(/export function cleanBase[\s\S]*?\n}/)[0].replace('export ', '')}; return cleanBase;`)();
  const wsUrl = new Function('cleanBase', `${src.match(/export function wsUrl[\s\S]*?\n}/)[0].replace('export ', '')}; return wsUrl;`)(cleanBase);
  assert.equal(cleanBase('http://x:1/// '), 'http://x:1');
  assert.equal(wsUrl('https://demo.example/', '/api/live'), 'wss://demo.example/api/live');
});

test('player overlay picks the trajectory box nearest the current time, within tolerance', () => {
  const boxAt = load('src/components/VideoPlayer.js', 'boxAt');
  const tr = [[1.0, [0, 0, 10, 10]], [1.1, [5, 5, 15, 15]], [2.0, [9, 9, 19, 19]]];
  assert.deepEqual(boxAt(tr, 1.08), [5, 5, 15, 15]);
  assert.equal(boxAt(tr, 1.6), null);          // 0.4 s from the nearest point: no box drawn
  assert.equal(boxAt([], 1), null);
});
