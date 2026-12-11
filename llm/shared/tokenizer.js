// Byte-level BPE matching this model's Hugging Face tokenizer.json.
export default class Tokenizer {
  constructor(config) {
    if (config.model.type !== "BPE" || config.normalizer !== null) {
      throw new Error("Unsupported tokenizer configuration.");
    }
    this.vocab = config.model.vocab;
    this.tokens = Object.fromEntries(
      Object.entries(this.vocab).map(([text, id]) => [id, text]),
    );
    this.ranks = new Map(
      config.model.merges.map((pair, rank) => [JSON.stringify(pair), rank]),
    );
    this.special = new Map(
      config.added_tokens.map(({ content, id }) => [content, id]),
    );
    const bytes = [...Array(94)]
      .map((_, i) => i + 33)
      .concat(
        [...Array(12)].map((_, i) => i + 161),
        [...Array(82)].map((_, i) => i + 174),
      );
    const included = new Set(bytes);
    const characters = [...bytes];
    for (let byte = 0, extra = 0; byte < 256; byte++) {
      if (!included.has(byte)) {
        bytes.push(byte);
        characters.push(256 + extra++);
      }
    }
    this.encodeByte = new Map(
      bytes.map((byte, i) => [byte, String.fromCodePoint(characters[i])]),
    );
    this.decodeByte = new Map(
      [...this.encodeByte].map(([byte, char]) => [char, byte]),
    );
    this.cache = new Map();
  }

  encode(text) {
    const ids = [];
    // Added special tokens are recognized before byte-level pretokenization.
    const specials = [...this.special.keys()]
      .map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))
      .join("|");
    for (const segment of text.split(new RegExp(`(${specials})`, "u"))) {
      if (this.special.has(segment)) {
        ids.push(this.special.get(segment));
        continue;
      }
      const pieces =
        segment.match(
          /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu,
        ) ?? [];
      for (const piece of pieces) {
        const encoded = [...new TextEncoder().encode(piece)]
          .map((b) => this.encodeByte.get(b))
          .join("");
        if (!this.cache.has(encoded)) {
          let symbols = [...encoded];
          while (symbols.length > 1) {
            let best = Infinity;
            let at = -1;
            for (let i = 0; i < symbols.length - 1; i++) {
              const rank = this.ranks.get(
                JSON.stringify([symbols[i], symbols[i + 1]]),
              );
              if (rank !== undefined && rank < best) {
                best = rank;
                at = i;
              }
            }
            if (at < 0) break;
            symbols.splice(at, 2, symbols[at] + symbols[at + 1]);
          }
          this.cache.set(
            encoded,
            symbols.map((s) => {
              if (this.vocab[s] === undefined)
                throw new Error("Unknown tokenizer symbol.");
              return this.vocab[s];
            }),
          );
        }
        ids.push(...this.cache.get(encoded));
      }
    }
    return ids;
  }

  bytes(id) {
    return Uint8Array.from(
      [...this.tokens[id]].map((char) => this.decodeByte.get(char)),
    );
  }
}
