import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const source = readFileSync(join(root, 'src', 'i18n.js'), 'utf8');
// Evaluate only the STRINGS object (no React import needed).
const objectText = source.slice(source.indexOf('export const STRINGS = ') + 'export const STRINGS = '.length, source.indexOf('};\n\nexport const LangContext') + 1);
const STRINGS = new Function(`return (${objectText});`)();

test('every key exists in Arabic and English', () => {
  const ar = Object.keys(STRINGS.ar).sort(), en = Object.keys(STRINGS.en).sort();
  assert.deepEqual(ar, en);
  for (const k of ar) {
    assert.ok(STRINGS.ar[k].trim(), `empty ar ${k}`);
    assert.ok(STRINGS.en[k].trim(), `empty en ${k}`);
  }
});

test('Arabic strings are Arabic (except names of models and units)', () => {
  const allowedLatin = new Set(['macroF1', 'auc', 'switchLang']);
  for (const [k, v] of Object.entries(STRINGS.ar)) {
    if (allowedLatin.has(k)) continue;
    assert.match(v, /[؀-ۿ]/, `ar.${k} has no Arabic: ${v}`);
  }
});

test('every t("key") used in the app exists', () => {
  const files = [join(root, 'App.js'), ...readdirSync(join(root, 'src', 'screens')).map(f => join(root, 'src', 'screens', f)),
    ...readdirSync(join(root, 'src', 'components')).map(f => join(root, 'src', 'components', f))];
  const used = new Set();
  for (const f of files) {
    for (const m of readFileSync(f, 'utf8').matchAll(/\bt\('([a-zA-Z_]+)'\)/g)) used.add(m[1]);
    for (const m of readFileSync(f, 'utf8').matchAll(/\['[a-z]+', '([a-zA-Z]+)'(?:, [A-Z][a-zA-Z]+)?\]/g)) used.add(m[1]);
  }
  for (const k of used) assert.ok(k in STRINGS.en, `missing key ${k}`);
  for (const k of ['model_svm', 'model_mlp', 'model_movinet_clip', 'model_movinet_window']) assert.ok(k in STRINGS.en);
});

test('screens contain no hard-coded user text outside i18n', () => {
  for (const f of readdirSync(join(root, 'src', 'screens'))) {
    const text = readFileSync(join(root, 'src', 'screens', f), 'utf8');
    assert.doesNotMatch(text, /[؀-ۿ]/, `${f} has Arabic text outside i18n.js`);
  }
});

test('keys built at runtime (statuses, stages, modes, settings...) exist', () => {
  const dyn = {
    status: ['pending', 'verified', 'false_positive', 'uncertain', 'resolved'], verdict: ['littering_candidate', 'uncertain', 'dismissed'],
    interp: ['left_behind', 'object_retrieved', 'pre_existing', 'no_actor_nearby', 'no_object_located', 'unclear'],
    model: ['svm', 'mlp', 'movinet_clip', 'movinet_window', 'hybrid', 'hybrid_stacker'], mode: ['fast', 'balanced', 'high', 'fast_desc', 'balanced_desc', 'high_desc'],
    job: ['queued', 'running', 'done', 'failed', 'cancelled'],
    stage: ['queued', 'requeued', 'starting', 'timeline', 'models', 'locating', 'evidence', 'done', 'failed', 'cancelled'],
    fusion: ['stacker', 'average', 'window_only'], origin: ['video', 'live'], sort: ['newest', 'oldest', 'confidence', 'status'],
    stream: ['starting', 'running', 'reconnecting', 'failed', 'finished', 'stopped'], role: ['viewer', 'reviewer', 'admin'], roleDesc: ['viewer', 'reviewer', 'admin'],
    split: ['fit', 'validation', 'test'], train: ['running', 'succeeded', 'failed'], group: ['analysis', 'evidence', 'privacy', 'live', 'waste'],
    kind: ['littering', 'dumping'], owner: ['person', 'moving', 'vehicle'],
    cmp: ['stacker_10fold', 'average_rule_nested', 'average_rule_in_sample'],
  };
  for (const [prefix, names] of Object.entries(dyn)) for (const n of names) assert.ok(`${prefix}_${n}` in STRINGS.en, `missing ${prefix}_${n}`);
  // every server setting has a label (setting "a.b" -> key "set_a_b")
  const settingsSrc = readFileSync(join(root, '..', 'backend', 'wastewatch', 'settings_store.py'), 'utf8');
  const names = [...settingsSrc.matchAll(/"((?:analysis|evidence|privacy|live|waste)\.[a-z_]+)"\s*:/g)].map(m => m[1]);
  assert.ok(names.length >= 10);
  for (const n of names) assert.ok(`set_${n.replace('.', '_')}` in STRINGS.en, `missing label for setting ${n}`);
});
