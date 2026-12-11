import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import Tokenizer from '../llm/generalchat/tokenizer.js';

const directory = new URL('../llm/generalchat/', import.meta.url);
const manifest = JSON.parse(await readFile(new URL('manifest.json', directory), 'utf8'));
const hash = data => createHash('sha256').update(data).digest('hex');

test('every model chunk is below 50 MB and matches its integrity manifest', async () => {
  const combined = createHash('sha256');
  let total = 0;
  for (const spec of manifest.chunks) {
    const bytes = await readFile(new URL(spec.file, directory));
    assert.equal(bytes.length, spec.bytes);
    assert.ok(bytes.length < 50_000_000);
    assert.ok(bytes.length < 25 * 1024 * 1024, 'Fits Cloudflare static assets');
    assert.equal(hash(bytes), spec.sha256);
    combined.update(bytes);
    total += bytes.length;
  }
  assert.equal(total, manifest.bytes);
  assert.equal(combined.digest('hex'), manifest.sha256);
  const bytes = await readFile(new URL(manifest.tokenizer.file, directory));
  assert.equal(hash(bytes), manifest.tokenizer.sha256);
});

test('JavaScript BPE matches fixtures produced by the original Python tokenizer', async () => {
  const tokenizer = new Tokenizer(JSON.parse(await readFile(new URL('tokenizer.json', directory), 'utf8')));
  const fixtures = JSON.parse(await readFile(new URL('tokenizer-fixtures.json', import.meta.url), 'utf8'));
  for (const fixture of fixtures) {
    const tokens = tokenizer.encode(fixture.text);
    assert.deepEqual(tokens, fixture.tokens, fixture.text);
    const decoder = new TextDecoder();
    const text = tokens.map(id => decoder.decode(tokenizer.bytes(id), { stream: true })).join('') + decoder.decode();
    assert.equal(text, fixture.text);
  }
  assert.deepEqual(tokenizer.encode('<|user|>Hi<|end|>'), [3, ...tokenizer.encode('Hi'), 1]);
});

test('importing the model does not initialize a worker or fetch weights', async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = () => { throw new Error('Unexpected download on import'); };
  try {
    const model = await import('snowcone/llm/generalchat');
    assert.equal(typeof model.default, 'function');
    const utility = await import('snowcone/utils/queue');
    assert.equal(typeof utility.default, 'function');
  } finally {
    globalThis.fetch = originalFetch;
  }
});

