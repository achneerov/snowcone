import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const root = new URL("../", import.meta.url);
const read = async (path) =>
  JSON.parse(await readFile(new URL(path, root), "utf8"));

test("published scores describe the exact shipped models and saved raw answers", async () => {
  const summary = await read("public/evaluation.json");
  for (const [key, model] of [
    ["baseline", "generalchat"],
    ["candidate", "math30m-v2"],
  ]) {
    const manifest = await read(`llm/${model}/manifest.json`);
    const result = await read(`experiments/${key === "baseline" ? "math-v1" : "math-v2"}/results/${key}.json`);
    assert.equal(summary[key].model_sha256, manifest.sha256);
    assert.equal(result.model_sha256, manifest.sha256);
    assert.equal(result.total, summary.total);
    assert.equal(result.results.length, result.total);
    const correct = result.results.filter((row) => row.correct).length;
    assert.equal(correct, result.correct);
    assert.equal(summary[key].correct, correct);
    assert.equal(result.dataset_sha256, summary.dataset_sha256);
  }
});
