import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

// A script/DOM-contract smoke check, not a browser rendering test. It also runs
// while the display is asleep and catches accidental automatic model downloads.
test("the page initializes and changing models does not download weights", async () => {
  const html = await readFile(
    new URL("../public/index.html", import.meta.url),
    "utf8",
  );
  const summary = JSON.parse(
    await readFile(
      new URL("../public/evaluation.json", import.meta.url),
      "utf8",
    ),
  );
  const elements = new Map();
  function element(attributes = "") {
    return {
      value: "",
      textContent: "",
      disabled: /\bdisabled\b/.test(attributes),
      dataset: {},
      listeners: {},
      append() {},
      focus() {},
      addEventListener(name, handler) {
        this.listeners[name] = handler;
      },
    };
  }
  for (const match of html.matchAll(/<\w+\b[^>]*\bid="([^"]+)"[^>]*>/g)) {
    assert.ok(!elements.has(match[1]), `Duplicate id: ${match[1]}`);
    elements.set(match[1], element(match[0]));
  }
  elements.get("model").value = html.match(/<option value="([^"]+)"/)[1];
  const examples = [
    ...html.matchAll(/<button\b([^>]*data-prompt="([^"]+)"[^>]*)>/g),
  ].map((match) => {
    const id = match[1].match(/\bid="([^"]+)"/);
    const button = id ? elements.get(id[1]) : element(match[1]);
    button.dataset.prompt = match[2];
    return button;
  });
  const document = {
    getElementById: (id) => elements.get(id) ?? null,
    querySelectorAll: () => examples,
    createElement: () => element(),
  };
  const requests = [];
  const fetch = async (url) => {
    requests.push(url);
    return { ok: true, json: async () => summary };
  };
  const script = html.match(/<script type="module">([\s\S]*?)<\/script>/)[1];
  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
  await new AsyncFunction("document", "fetch", script)(document, fetch);
  assert.equal(elements.get("model").value, summary.default_model);
  assert.equal(elements.get("generate").disabled, true);
  assert.equal(elements.get("load").disabled, false);
  assert.equal(
    elements.get("candidate-score").textContent,
    `${((100 * summary.candidate.correct) / summary.total).toFixed(1)}%`,
  );
  assert.equal(
    elements.get("svamp-candidate-score").textContent,
    `${((100 * summary.svamp.candidate.correct) / summary.svamp.total).toFixed(1)}%`,
  );
  assert.ok(
    elements
      .get("benchmark-note")
      .textContent.includes("Both benchmarks informed"),
  );
  assert.equal(examples.length, 3);
  examples[0].listeners.click();
  assert.equal(elements.get("prompt").value, "What is 12 + 7?");
  const select = elements.get("model");
  select.value = "generalchat";
  select.listeners.change();
  assert.equal(elements.get("third-example").textContent, "Say hello");
  select.value = "math30m-v3";
  select.listeners.change();
  assert.equal(elements.get("third-example").textContent, "Division");
  assert.equal(elements.get("generate").disabled, true);
  assert.deepEqual(requests, ["./evaluation.json"]);
});
