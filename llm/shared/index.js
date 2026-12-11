// Shared runtime; model entry points supply their own asset directory.
export default async function loadModel({
  assetsURL,
  onProgress = () => {},
} = {}) {
  const url = new URL("./worker.js", import.meta.url);
  // A module bootstrap also supports importing this package from a CORS-enabled CDN.
  const bootstrap = URL.createObjectURL(
    new Blob([`import ${JSON.stringify(url.href)};`], {
      type: "text/javascript",
    }),
  );
  const worker = new Worker(bootstrap, { type: "module" });
  let busy = false;
  let disposed = false;
  let nextId = 0;
  try {
    await new Promise((resolve, reject) => {
      const fail = (event) => {
        cleanup();
        reject(new Error(event.message || "Model worker failed to start."));
      };
      const receive = ({ data }) => {
        if (data.type === "progress") onProgress(data);
        if (data.type === "ready") {
          cleanup();
          resolve();
        }
        if (data.type === "error") {
          cleanup();
          reject(new Error(data.message));
        }
      };
      const cleanup = () => {
        worker.removeEventListener("message", receive);
        worker.removeEventListener("error", fail);
      };
      worker.addEventListener("message", receive);
      worker.addEventListener("error", fail);
      worker.postMessage({ type: "load", assetsURL: assetsURL.href });
    });
  } catch (error) {
    worker.terminate();
    throw error;
  } finally {
    URL.revokeObjectURL(bootstrap);
  }

  return {
    async *generate(
      prompt,
      { maxTokens = 128, temperature = 0.45, signal } = {},
    ) {
      if (disposed)
        throw new Error("Model has been disposed. Reload it to continue.");
      if (busy) throw new Error("A response is already being generated.");
      if (signal?.aborted)
        throw new DOMException("Generation stopped.", "AbortError");
      busy = true;
      const id = ++nextId;
      const queue = [];
      let wake;
      let finished = false;
      let finish;
      const completion = new Promise((resolve) => {
        finish = resolve;
      });
      const receive = ({ data }) => {
        if (data.id !== id) return;
        queue.push(data);
        if (data.type === "done" || data.type === "error") {
          finished = true;
          finish();
        }
        wake?.();
      };
      const fail = (event) =>
        receive({
          data: {
            id,
            type: "error",
            message: event.message || "Inference worker failed.",
          },
        });
      const stop = () => worker.postMessage({ type: "stop", id });
      worker.addEventListener("message", receive);
      worker.addEventListener("error", fail);
      signal?.addEventListener("abort", stop, { once: true });
      worker.postMessage({
        type: "generate",
        id,
        prompt,
        maxTokens,
        temperature,
      });
      try {
        while (true) {
          if (!queue.length)
            await new Promise((resolve) => {
              wake = resolve;
            });
          const item = queue.shift();
          if (item.type === "error") throw new Error(item.message);
          if (item.type === "done") break;
          if (item.type === "token") yield item.text;
        }
      } finally {
        if (!finished) {
          stop();
          await completion;
        }
        worker.removeEventListener("message", receive);
        worker.removeEventListener("error", fail);
        signal?.removeEventListener("abort", stop);
        busy = false;
      }
    },
    dispose() {
      if (busy) throw new Error("Stop generation before disposing the model.");
      disposed = true;
      worker.terminate();
    },
  };
}
