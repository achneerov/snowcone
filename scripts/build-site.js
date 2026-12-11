import { cp, mkdir, readdir, readFile, rm, stat } from 'node:fs/promises';

const root = new URL('../', import.meta.url);
const source = new URL('llm/', root);
const destination = new URL('public/llm/', root);
for (const directory of await readdir(source, { withFileTypes: true })) {
  if (!directory.isDirectory()) continue;
  const model = new URL(`${directory.name}/`, source);
  const manifest = JSON.parse(await readFile(new URL('manifest.json', model), 'utf8'));
  for (const file of [...manifest.chunks, manifest.tokenizer]) {
    const info = await stat(new URL(file.file, model));
    if (info.size !== file.bytes || info.size >= 25 * 1024 * 1024) {
      throw new Error(`Invalid size or Cloudflare asset limit exceeded: ${directory.name}/${file.file}`);
    }
  }
}
await rm(destination, { recursive: true, force: true });
await mkdir(destination, { recursive: true });
await cp(source, destination, { recursive: true });
console.log('Website ready. Model assets are served individually, only when requested.');
