import { cp, mkdir, readdir, readFile, rm, stat } from "node:fs/promises";
import { createHash } from "node:crypto";

const root = new URL("../", import.meta.url);
const source = new URL("llm/", root);
const destination = new URL("public/llm/", root);
for (const directory of await readdir(source, { withFileTypes: true })) {
  if (!directory.isDirectory()) continue;
  if (directory.name === "shared") continue;
  const model = new URL(`${directory.name}/`, source);
  const manifest = JSON.parse(
    await readFile(new URL("manifest.json", model), "utf8"),
  );
  const combined = createHash("sha256");
  let total = 0;
  for (const file of [...manifest.chunks, manifest.tokenizer]) {
    const info = await stat(new URL(file.file, model));
    if (info.size !== file.bytes || info.size >= 25 * 1024 * 1024) {
      throw new Error(
        `Invalid size or Cloudflare asset limit exceeded: ${directory.name}/${file.file}`,
      );
    }
    const bytes = await readFile(new URL(file.file, model));
    if (createHash("sha256").update(bytes).digest("hex") !== file.sha256) {
      throw new Error(`Invalid SHA-256: ${directory.name}/${file.file}`);
    }
    if (file !== manifest.tokenizer) {
      combined.update(bytes);
      total += bytes.length;
    }
  }
  if (total !== manifest.bytes || combined.digest("hex") !== manifest.sha256) {
    throw new Error(`Invalid combined model: ${directory.name}`);
  }
}
await rm(destination, { recursive: true, force: true });
await mkdir(destination, { recursive: true });
await cp(source, destination, { recursive: true });
console.log(
  "Website ready. Model assets are served individually, only when requested.",
);
