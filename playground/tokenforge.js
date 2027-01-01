// tokenforge encoder in JavaScript, for the browser playground.
// A line-for-line port of tokenforge/pretokenize.py and Tokenizer._bpe, so it
// produces the same ids as the Python package (checked by
// scripts/build_playground.py against every held-out slice with Node).
(function (root) {
  "use strict";

  const LETTER = /\p{L}/u;
  const MARK = /\p{M}/u;
  const NUMBER = /\p{N}/u;
  // Unicode White_Space, the same set as Python's str.isspace() minus the four
  // ASCII information separators. JavaScript's \s also matches U+FEFF, which
  // is not White_Space, so it is not used here.
  const SPACE = new Set(
    "\t\n\v\f\r \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
  );
  const JOINERS = new Set("\u200c\u200d");
  const CONTRACTIONS = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];
  const MAX_DIGITS = 3;

  const isLetter = (c) => LETTER.test(c);
  const isMark = (c) => MARK.test(c);
  const isNumber = (c) => NUMBER.test(c);
  const isSpace = (c) => SPACE.has(c);

  function pretokenize(text) {
    const ch = Array.from(text); // code points, like Python str indexing
    const n = ch.length;
    const pieces = [];
    let i = 0;
    let pendingSpace = false;
    while (i < n) {
      const c = ch[i];
      if (isSpace(c)) {
        let j = i;
        while (j < n && isSpace(ch[j])) j++;
        if (j >= n) {
          pieces.push(ch.slice(i, j).join(""));
          i = j;
          continue;
        }
        if (ch[j - 1] === " ") {
          if (j - i > 1) pieces.push(ch.slice(i, j - 1).join(""));
          pendingSpace = true;
        } else {
          pieces.push(ch.slice(i, j).join(""));
        }
        i = j;
        continue;
      }
      const start = i;
      let matched = 0;
      if (c === "'") {
        const head = ch
          .slice(i, i + 3)
          .map((x) => (x.charCodeAt(0) < 128 && x.length === 1 ? x.toLowerCase() : "\0"))
          .join("");
        for (const k of CONTRACTIONS) {
          if (head.startsWith(k)) {
            matched = k.length;
            break;
          }
        }
      }
      if (matched) {
        i += matched;
      } else if (isLetter(c)) {
        while (i < n && isLetter(ch[i])) {
          i++;
          while (i < n && (isMark(ch[i]) || JOINERS.has(ch[i]))) i++;
        }
      } else if (isNumber(c)) {
        const stop = i + MAX_DIGITS;
        while (i < n && i < stop && isNumber(ch[i])) i++;
        while (i < n && isMark(ch[i])) i++;
      } else {
        while (i < n && !(isSpace(ch[i]) || isLetter(ch[i]) || isNumber(ch[i]))) i++;
      }
      if (i === start) i++;
      let piece = ch.slice(start, i).join("");
      if (pendingSpace) {
        piece = " " + piece;
        pendingSpace = false;
      }
      pieces.push(piece);
    }
    return pieces;
  }

  class Tokenizer {
    // model: {merges: [[a, b], ...] as ids, special_tokens: {str: id}, normalization}
    constructor(model) {
      this.normalization = model.normalization || null;
      this.merges = new Map();
      this.vocab = [];
      for (let b = 0; b < 256; b++) this.vocab.push(new Uint8Array([b]));
      model.merges.forEach(([a, b], rank) => {
        const id = 256 + rank;
        this.merges.set(a * 1048576 + b, id);
        const left = this.vocab[a];
        const right = this.vocab[b];
        const merged = new Uint8Array(left.length + right.length);
        merged.set(left);
        merged.set(right, left.length);
        this.vocab.push(merged);
      });
      this.special = model.special_tokens || {};
      for (const [tok, id] of Object.entries(this.special)) {
        this.vocab[id] = new TextEncoder().encode(tok);
      }
      this.cache = new Map();
      this.encoder = new TextEncoder();
    }

    get vocabSize() {
      return this.vocab.length;
    }

    bpe(bytes) {
      const ids = Array.from(bytes);
      while (ids.length >= 2) {
        let best = Infinity;
        let at = -1;
        for (let k = 0; k < ids.length - 1; k++) {
          const id = this.merges.get(ids[k] * 1048576 + ids[k + 1]);
          if (id !== undefined && id < best) {
            best = id;
            at = k;
          }
        }
        if (at < 0) break;
        ids.splice(at, 2, best);
      }
      return ids;
    }

    encode(text) {
      if (this.normalization) text = text.normalize(this.normalization);
      const out = [];
      for (const piece of pretokenize(text)) {
        let ids = this.cache.get(piece);
        if (!ids) {
          ids = this.bpe(this.encoder.encode(piece));
          if (this.cache.size > 200000) this.cache.clear();
          this.cache.set(piece, ids);
        }
        for (const id of ids) out.push(id);
      }
      return out;
    }

    tokenBytes(id) {
      return this.vocab[id];
    }
  }

  const api = { Tokenizer, pretokenize };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.TokenForge = api;
})(typeof self !== "undefined" ? self : this);
