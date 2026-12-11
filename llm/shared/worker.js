import Tokenizer from "./tokenizer.js";

const runtimeBase = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
let ort, session, tokenizer, manifest;
let active = null;
let stopped = false;
let assetsURL;

async function sha256(bytes) {
  return [...new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))]
    .map((byte) => byte.toString(16).padStart(2, "0"))
    .join("");
}

async function fetchChecked(spec, progress) {
  const url = new URL(spec.file, assetsURL);
  const cacheKey = new URL(url);
  cacheKey.searchParams.set("sha256", spec.sha256);
  let cache;
  try {
    cache = await caches.open("snowcone-generalchat-v1");
  } catch {
    /* Cache is optional. */
  }
  const cached = await cache?.match(cacheKey);
  const response = cached ?? (await fetch(url));
  if (!response.ok)
    throw new Error(`Download failed (${response.status}): ${spec.file}`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (
    bytes.byteLength !== spec.bytes ||
    (await sha256(bytes)) !== spec.sha256
  ) {
    await cache?.delete(cacheKey);
    throw new Error(
      `Integrity check failed: ${spec.file}. Reload and try again.`,
    );
  }
  progress?.(bytes.byteLength);
  if (!cached) {
    try {
      await cache?.put(cacheKey, new Response(bytes));
    } catch {
      /* Storage may be full or disabled. */
    }
  }
  return bytes;
}

async function load(baseURL) {
  assetsURL = new URL(baseURL);
  const response = await fetch(new URL("./manifest.json", assetsURL), {
    cache: "no-cache",
  });
  if (!response.ok)
    throw new Error(`Model manifest unavailable (${response.status}).`);
  manifest = await response.json();
  let loaded = 0;
  const total = manifest.bytes + manifest.tokenizer.bytes;
  const progress = (count) => {
    loaded += count;
    postMessage({ type: "progress", loaded, total });
  };
  const tokenBytes = await fetchChecked(manifest.tokenizer, progress);
  tokenizer = new Tokenizer(JSON.parse(new TextDecoder().decode(tokenBytes)));
  const model = new Uint8Array(manifest.bytes);
  let offset = 0;
  for (const chunk of manifest.chunks) {
    const bytes = await fetchChecked(chunk, progress);
    model.set(bytes, offset);
    offset += bytes.byteLength;
  }
  if (offset !== model.byteLength || (await sha256(model)) !== manifest.sha256)
    throw new Error("Model integrity check failed.");
  postMessage({
    type: "progress",
    loaded,
    total,
    stage: "Preparing inference engine…",
  });
  ort = await import(runtimeBase + "ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = runtimeBase;
  ort.env.wasm.numThreads = 1;
  session = await ort.InferenceSession.create(model, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  postMessage({ type: "ready" });
}

function sample(logits, temperature, recent) {
  const scores = Float32Array.from(logits);
  for (const id of [0, 2, 3, 4, 5]) scores[id] = -Infinity;
  if (temperature === 0)
    return scores.reduce(
      (best, score, id) => (score > scores[best] ? id : best),
      0,
    );
  for (const id of new Set(recent.slice(-48))) scores[id] -= 0.35;
  const top = Array.from(scores, (score, id) => ({ score, id }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 40);
  const probabilities = top.map(({ score }) =>
    Math.exp((score - top[0].score) / temperature),
  );
  let draw =
    Math.random() *
    probabilities.reduce((sum, probability) => sum + probability, 0);
  for (let i = 0; i < top.length; i++) {
    draw -= probabilities[i];
    if (draw <= 0) return top[i].id;
  }
  return top.at(-1).id;
}

async function generate({ id, prompt, maxTokens, temperature }) {
  if (!session) throw new Error("Load the model first.");
  if (typeof prompt !== "string" || !prompt.trim())
    throw new Error("Enter a prompt.");
  if (!Number.isSafeInteger(maxTokens) || maxTokens < 1 || maxTokens > 512)
    throw new Error("maxTokens must be between 1 and 512.");
  if (!Number.isFinite(temperature) || temperature < 0 || temperature > 2)
    throw new Error("temperature must be between 0 and 2.");
  const context = [0, 3, ...tokenizer.encode(prompt), 1, 4];
  if (context.length >= manifest.contextLength)
    throw new Error(
      "Prompt too long. This model supports 512 tokens; try a shorter prompt.",
    );
  let input = context;
  let pastK = new ort.Tensor("float32", new Float32Array(0), [16, 1, 2, 0, 64]);
  let pastV = new ort.Tensor("float32", new Float32Array(0), [16, 1, 2, 0, 64]);
  const generated = [];
  const decoder = new TextDecoder();
  try {
    for (
      let i = 0;
      i < Math.min(maxTokens, manifest.contextLength - context.length);
      i++
    ) {
      if (stopped) break;
      const ids = new ort.Tensor("int64", BigInt64Array.from(input, BigInt), [
        1,
        input.length,
      ]);
      let result;
      try {
        result = await session.run({
          input_ids: ids,
          past_k: pastK,
          past_v: pastV,
        });
      } finally {
        ids.dispose();
      }
      pastK.dispose();
      pastV.dispose();
      pastK = result.present_k;
      pastV = result.present_v;
      const next = sample(result.logits.data, temperature, generated);
      result.logits.dispose();
      if (stopped || next === 1) break;
      generated.push(next);
      const text = decoder.decode(tokenizer.bytes(next), { stream: true });
      if (text) postMessage({ type: "token", id, text });
      input = [next];
      // Yield to the worker's message queue so Stop is processed between tokens.
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    const tail = decoder.decode();
    if (tail) postMessage({ type: "token", id, text: tail });
    postMessage({ type: "done", id });
  } finally {
    pastK.dispose();
    pastV.dispose();
  }
}

self.addEventListener("message", async ({ data }) => {
  if (data.type === "stop") {
    if (active === data.id) stopped = true;
    return;
  }
  try {
    if (data.type === "load") await load(data.assetsURL);
    if (data.type === "generate") {
      if (active !== null)
        throw new Error("A response is already being generated.");
      active = data.id;
      stopped = false;
      try {
        await generate(data);
      } finally {
        active = null;
      }
    }
  } catch (error) {
    postMessage({ type: "error", id: data.id, message: error.message });
  }
});
