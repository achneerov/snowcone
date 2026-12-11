import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const root = new URL("../", import.meta.url);
const read = async (path) =>
  JSON.parse(await readFile(new URL(path, root), "utf8"));

async function verify(model, path, score, total, datasetHash) {
  const manifest = await read(`llm/${model}/manifest.json`);
  const result = await read(path);
  assert.equal(score.model_sha256, manifest.sha256);
  assert.equal(result.model_sha256, manifest.sha256);
  assert.equal(result.total, total);
  assert.equal(result.results.length, total);
  assert.equal(result.dataset_sha256, datasetHash);
  for (const row of result.results) {
    assert.equal(
      row.correct,
      Number.isFinite(row.predicted) && row.predicted === Number(row.expected),
    );
  }
  const correct = result.results.filter((row) => row.correct).length;
  assert.equal(result.correct, correct);
  assert.equal(score.correct, correct);
}

test("published benchmark scores match complete saved outputs and exact shipped models", async () => {
  const summary = await read("public/evaluation.json");
  assert.equal(summary.total, 180);
  assert.equal(summary.svamp.total, 1000);
  assert.equal(
    summary.dataset_sha256,
    "c3a154a48f87e7c38b41f2ad9d878f4b274c843efdabb4ebc0b9958d61f5887c",
  );
  assert.equal(
    summary.svamp.dataset_sha256,
    "d9d3becb249a5c72764a7345de016014d73c12e93a9667af9a24ce9295467722",
  );
  const previous = summary.previous;
  const comparisons = [
    ["generalchat", "math-v1", "baseline", summary.baseline],
    [
      "math30m-v2",
      "math-v2",
      "candidate",
      {
        correct: previous.multiarith_correct,
        model_sha256: previous.model_sha256,
      },
    ],
    ["math30m-v3", "math-v3", "candidate", summary.candidate],
  ];
  for (const [model, experiment, file, score] of comparisons) {
    await verify(
      model,
      `experiments/${experiment}/results/${file}.json`,
      score,
      summary.total,
      summary.dataset_sha256,
    );
  }
  for (const [model, experiment, file, score] of [
    ["generalchat", "math-v2", "svamp-baseline", summary.svamp.baseline],
    [
      "math30m-v2",
      "math-v2",
      "svamp-candidate",
      { correct: previous.svamp_correct, model_sha256: previous.model_sha256 },
    ],
    ["math30m-v3", "math-v3", "svamp-candidate", summary.svamp.candidate],
  ]) {
    await verify(
      model,
      `experiments/${experiment}/results/${file}.json`,
      score,
      summary.svamp.total,
      summary.svamp.dataset_sha256,
    );
  }
});
