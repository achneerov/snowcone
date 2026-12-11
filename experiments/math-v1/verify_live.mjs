// Exercise the deployed inference worker with the same WASM engine in Node,
// without opening a browser or waking the display. This is not a browser UI test.
// Usage: node verify_live.mjs https://site.example/ /path/to/onnxruntime-web/dist/
import assert from "node:assert/strict";
import { readFile, writeFile, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { Worker } from "node:worker_threads";

const [base, runtime, modelName = "math30m"] = process.argv.slice(2);
if (!base || !runtime)
  throw Error(
    "Pass the site URL and an installed onnxruntime-web/dist directory.",
  );
const root = new URL("../../", import.meta.url);
const sourceURL = new URL("llm/shared/worker.js", base);
const response = await fetch(sourceURL);
assert.equal(response.status, 200);
let source = await response.text();
assert.equal(
  source,
  await readFile(new URL("llm/shared/worker.js", root), "utf8"),
);
const tokenizerResponse = await fetch(new URL("llm/shared/tokenizer.js", base));
assert.equal(tokenizerResponse.status, 200);
assert.equal(
  await tokenizerResponse.text(),
  await readFile(new URL("llm/shared/tokenizer.js", root), "utf8"),
);
source = source.replace(
  'import Tokenizer from "./tokenizer.js";',
  `import Tokenizer from ${JSON.stringify(new URL("llm/shared/tokenizer.js", root).href)};`,
);
source = source.replace(
  /const runtimeBase = .*?;/,
  `const runtimeBase = ${JSON.stringify(pathToFileURL(resolve(runtime) + "/").href)};`,
);
const directory = await mkdtemp(join(tmpdir(), "snowcone-wasm-"));
const path = join(directory, "worker.mjs");
await writeFile(
  path,
  `import {parentPort} from 'node:worker_threads';
globalThis.self=globalThis;
globalThis.postMessage=data=>parentPort.postMessage(data);
globalThis.addEventListener=(_,callback)=>parentPort.on('message',data=>callback({data}));
${source}`,
);
const worker = new Worker(path);
let request;
worker.on("message", (data) => {
  if (data.type === "token") request.text += data.text;
  if (data.type === "error") request.reject(Error(data.message));
  if (data.type === "ready" || data.type === "done")
    request.resolve(request.text);
});
worker.on("error", (error) => request?.reject(error));
function send(message) {
  return new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(Error("Worker timed out")), 120000);
    request = {
      text: "",
      resolve: (value) => {
        clearTimeout(timeout);
        resolve(value);
      },
      reject: (error) => {
        clearTimeout(timeout);
        reject(error);
      },
    };
    worker.postMessage(message);
  });
}
try {
  const started = performance.now();
  await send({
    type: "load",
    assetsURL: new URL(`llm/${modelName}/`, base).href,
  });
  console.log(
    JSON.stringify({
      event: "loaded",
      seconds: (performance.now() - started) / 1000,
    }),
  );
  let id = 0;
  for (const prompt of [
    "What is 12 + 7?",
    "A shop has 4 boxes with 6 pencils each. It sells 5 pencils. How many remain?",
  ]) {
    const text = await send({
      type: "generate",
      id: ++id,
      prompt: prompt + "\nSolve step by step. End with Answer: <number>.",
      maxTokens: 128,
      temperature: 0,
    });
    assert.ok(text.length > 0);
    console.log(JSON.stringify({ event: "generated", prompt, text }));
  }
  await assert.rejects(
    send({
      type: "generate",
      id: ++id,
      prompt: "word ".repeat(600),
      maxTokens: 128,
      temperature: 0,
    }),
    /Prompt too long/,
  );
  const text = await send({
    type: "generate",
    id: ++id,
    prompt: "What is 2 + 2?\nSolve step by step. End with Answer: <number>.",
    maxTokens: 128,
    temperature: 0,
  });
  assert.ok(text.length > 0);
  console.log(JSON.stringify({ event: "recovered_after_error", text }));
} finally {
  await worker.terminate();
  await rm(directory, { recursive: true, force: true });
}
