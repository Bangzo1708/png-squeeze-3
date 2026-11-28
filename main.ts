// png-squeeze-3: a lossless PNG squeezer for 1280x720 RGBA screenshots.
//
// How it works, per instance:
//   1. Decode the stored input PNG to RGBA.
//   2. Analyse the picture once: opaque? grey? how many distinct colours?
//      any mid alpha? do all fully transparent pixels share one colour?
//   3. Build every colour form the picture can honestly take and screen
//      each one under several per-row filter plans (fixed filters, three
//      cheap heuristics, and a brute-force plan that weighs each row by a
//      real deflate against the filtered bytes that precede it). The
//      winner is the form whose filtered bytes deflate smallest at zlib
//      level 6, palette and tRNS overhead included.
//      Forms: palette (two orderings), grey, grey+alpha, RGB, RGB with a
//      tRNS key (only when every transparent pixel shares one colour and
//      no pixel is half transparent), and RGBA. Transparent pixels keep
//      their exact colour everywhere: no rewrite is ever applied to a
//      pixel the decoder would return.
//   4. Compress the winner with a from-scratch optimal-parsing deflate:
//      a 3-byte hash chain walked nearest-first, so the match a position
//      keeps is the longest among its recent occurrences (near matches
//      beat far ones of nearly the same length, which is what the parse
//      prices best); a dynamic-programming parse priced by real Huffman
//      lengths and re-priced from the parse it produced, length-limited
//      Huffman codes by package-merge, and a block split that cuts the
//      symbol stream where a fresh table pays for itself. The chain walk
//      is tiered by stream size (full, loosely capped, tightly capped)
//      so the whole set stays inside its wall budget.
//   5. Write the PNG (IHDR, PLTE, tRNS, IDAT, IEND only), decode it back
//      with the same decoder, and fall back to fixed-Paeth RGBA at zlib
//      level 9 if anything at all disagrees.
//
// Deterministic: no clock, no randomness, no environment reads except the
// input and output directories. One run over the whole set, fixed work
// budgets only, so two executions write the same bytes.
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateSync, inflateSync } from 'node:zlib';

// ---------------------------------------------------------------------------
// DEFLATE tables.
// ---------------------------------------------------------------------------

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const CLC_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

// Length symbol (257..285) for every match length 3..258.
const LEN_SYM = (() => {
  const t = new Uint16Array(259);
  for (let len = 3; len <= 258; len++) {
    let s = 0;
    while (s < 28 && len >= LEN_BASE[s + 1]) s++;
    t[len] = 257 + s;
  }
  return t;
})();

// Distance symbol (0..29) for every distance 1..32768.
const DIST_SYM = (() => {
  const t = new Uint8Array(32769);
  for (let d = 1; d <= 32768; d++) {
    let s = 0;
    while (s < 29 && d >= DIST_BASE[s + 1]) s++;
    t[d] = s;
  }
  return t;
})();

// ---------------------------------------------------------------------------
// PNG chunks, CRC-32, and a decoder for the formats the contest reads.
// ---------------------------------------------------------------------------

const PNG_SIG = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
const CHANS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

const CRC_TAB = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

function crc32(bytes, from, to) {
  let c = -1;
  for (let i = from; i < to; i++) c = CRC_TAB[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

const asciiBytes = (s) => Uint8Array.from(s, (ch) => ch.charCodeAt(0));

function assemblePng(chunks) {
  let size = PNG_SIG.length;
  for (const c of chunks) size += 12 + c.data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(PNG_SIG, 0);
  let at = PNG_SIG.length;
  for (const c of chunks) {
    view.setUint32(at, c.data.length);
    out.set(asciiBytes(c.type), at + 4);
    out.set(c.data, at + 8);
    view.setUint32(at + 8 + c.data.length, crc32(out, at + 4, at + 8 + c.data.length));
    at += 12 + c.data.length;
  }
  return out;
}

function ihdrBytes(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

function paethPredict(a, b, c) {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

// Decode a PNG of bit depth 8, non-interlaced, colour type 0/2/3/4/6, to
// RGBA. Returns { ok, rgba, width, height } or { ok: false, why }.
function decodePng(bytes) {
  const fail = (why) => ({ ok: false, why });
  if (!(bytes instanceof Uint8Array)) return fail('not bytes');
  if (bytes.length < PNG_SIG.length) return fail('shorter than the PNG signature');
  for (let i = 0; i < PNG_SIG.length; i++) if (bytes[i] !== PNG_SIG[i]) return fail('no PNG signature');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = PNG_SIG.length;
  let header = null;
  let palette = null;
  let trns = null;
  const idatParts = [];
  let seenIdat = false;
  let idatDone = false;
  let ended = false;
  while (at < bytes.length) {
    if (ended) return fail('bytes after IEND');
    if (at + 12 > bytes.length) return fail('a chunk is cut short');
    const len = view.getUint32(at);
    if (len > 0x7fffffff || at + 12 + len > bytes.length) return fail('a chunk claims bytes the file does not hold');
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    if (!/^[A-Za-z]{4}$/.test(type)) return fail('a chunk has no chunk type');
    if (crc32(bytes, at + 4, at + 8 + len) !== view.getUint32(at + 8 + len)) return fail(`the ${type} chunk fails its CRC`);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type !== 'IHDR' && type !== 'PLTE' && type !== 'tRNS' && type !== 'IDAT' && type !== 'IEND') return fail(`it holds a ${type} chunk`);
    if (header === null && type !== 'IHDR') return fail('its first chunk is not IHDR');
    if (type !== 'IDAT' && type !== 'IEND' && seenIdat) idatDone = true;
    if (type === 'IDAT' && idatDone) return fail('its IDAT chunks are not in a row');
    if (type === 'IHDR') {
      if (header !== null) return fail('it holds IHDR twice');
      if (len !== 13) return fail('its IHDR is not 13 bytes');
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      header = { width: dv.getUint32(0), height: dv.getUint32(4), depth: data[8], colourType: data[9], comp: data[10], filt: data[11], interlace: data[12] };
      if (header.width === 0 || header.height === 0) return fail('its width or height is 0');
      if (header.depth !== 8) return fail('its bit depth is not 8');
      if (!Object.hasOwn(CHANS, header.colourType)) return fail('its colour type is not 0, 2, 3, 4 or 6');
      if (header.comp !== 0 || header.filt !== 0) return fail('its compression or filter method is not 0');
      if (header.interlace !== 0) return fail('it is interlaced');
    } else if (type === 'PLTE') {
      if (palette !== null) return fail('it holds PLTE twice');
      if (header.colourType !== 3) return fail('it holds PLTE with a colour type other than 3');
      if (seenIdat) return fail('its PLTE follows IDAT');
      if (len === 0 || len % 3 !== 0 || len > 768) return fail('its PLTE is not 1 to 256 entries of 3 bytes');
      palette = data;
    } else if (type === 'tRNS') {
      if (trns !== null) return fail('it holds tRNS twice');
      if (seenIdat) return fail('its tRNS follows IDAT');
      const ct = header.colourType;
      if (ct === 3) {
        if (palette === null) return fail('its tRNS comes before PLTE');
        if (len > palette.length / 3) return fail('its tRNS holds more entries than its palette');
      } else if (ct === 0 || ct === 2) {
        if (len !== (ct === 0 ? 2 : 6)) return fail('its tRNS is not the right size for its colour type');
        for (let i = 0; i < len; i += 2) if (data[i] !== 0) return fail('its tRNS names a sample over 255');
      } else return fail('it holds tRNS with a colour type that takes none');
      trns = data;
    } else if (type === 'IDAT') {
      if (header.colourType === 3 && palette === null) return fail('its IDAT comes before PLTE');
      seenIdat = true;
      idatParts.push(data);
    } else {
      if (len !== 0) return fail('its IEND is not empty');
      ended = true;
    }
  }
  if (!ended) return fail('it has no IEND');
  if (idatParts.length === 0) return fail('it has no IDAT');
  const { width, height, colourType } = header;
  const bpp = CHANS[colourType];
  const stride = width * bpp;
  const want = height * (stride + 1);
  let raw;
  try {
    raw = inflateSync(idatParts.length === 1 ? idatParts[0] : Buffer.concat(idatParts), { maxOutputLength: want + 1 });
  } catch (err) {
    return fail(`its IDAT data is not one whole zlib stream (${String(err && err.message).split('\n')[0]})`);
  }
  if (raw.length !== want) return fail(`its IDAT data inflates to ${raw.length} bytes, not ${want}`);
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    if (ft > 4) return fail(`row ${y} has filter type ${ft}`);
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) samples.set(raw.subarray(src, src + stride), o);
    else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paethPredict(a, b, c);
      }
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) {
    rgba.set(samples);
  } else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3];
      lut[e * 4 + 1] = palette[e * 3 + 1];
      lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      if (e >= entries) return fail(`pixel ${i} names palette entry ${e} of ${entries}`);
      rgba[d] = lut[e * 4];
      rgba[d + 1] = lut[e * 4 + 1];
      rgba[d + 2] = lut[e * 4 + 2];
      rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { ok: true, width, height, colourType, rgba };
}

// ---------------------------------------------------------------------------
// One pass over the picture: what forms can it take?
// ---------------------------------------------------------------------------

// Returns opaque, grey, the distinct RGBA colours when there are at most
// 256 of them (null otherwise), whether any pixel is half transparent, and
// the single RGB every fully transparent pixel shares (null when they do
// not all share one, or when no pixel is transparent).
function analyse(rgba) {
  const n = rgba.length >>> 2;
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  let opaque = true;
  let grey = true;
  let halfAlpha = false;
  let transRgb = -1;
  let transRgbShared = true;
  let tooMany = false;
  const tally = new Map();
  for (let i = 0; i < n; i++) {
    const w = words[i];
    const r = w & 0xff;
    const g = (w >>> 8) & 0xff;
    const b = (w >>> 16) & 0xff;
    const a = (w >>> 24) & 0xff;
    if (a !== 255) opaque = false;
    if (r !== g || g !== b) grey = false;
    if (a === 0) {
      const rgb = (r << 16) | (g << 8) | b;
      if (transRgb === -1) transRgb = rgb;
      else if (transRgb !== rgb) transRgbShared = false;
    } else if (a !== 255) {
      halfAlpha = true;
    }
    if (!tooMany) {
      const seen = tally.get(w);
      if (seen === undefined) {
        if (tally.size >= 256) tooMany = true;
        else tally.set(w, 1);
      } else tally.set(w, seen + 1);
    }
  }
  let colours = null;
  if (!tooMany && tally.size > 0) {
    colours = [];
    for (const [word, count] of tally.entries()) {
      colours.push({
        word,
        r: word & 0xff,
        g: (word >>> 8) & 0xff,
        b: (word >>> 16) & 0xff,
        a: (word >>> 24) & 0xff,
        count,
      });
    }
  }
  return {
    opaque,
    grey,
    colours,
    halfAlpha,
    transKeyRgb: transRgb === -1 ? null : transRgbShared ? transRgb : null,
  };
}

// ---------------------------------------------------------------------------
// Colour forms.
// ---------------------------------------------------------------------------

// A palette form (colour type 3). `byLight` orders the opaque entries by
// brightness so a grey ramp stays smooth under the filters; otherwise the
// most used colour comes first. Transparent entries come first either way
// so the transparent key becomes a small index.
function buildPalette(rgba, colours, byLight) {
  if (!colours || colours.length === 0 || colours.length > 256) return null;
  const clear = colours.filter((c) => c.a !== 255).sort((x, y) => x.a - y.a);
  const solid = colours.filter((c) => c.a === 255);
  if (byLight) {
    solid.sort((x, y) => 0.2126 * x.r + 0.7152 * x.g + 0.0722 * x.b - (0.2126 * y.r + 0.7152 * y.g + 0.0722 * y.b));
  } else {
    solid.sort((x, y) => y.count - x.count);
  }
  const order = [...clear, ...solid];
  const slot = new Map(order.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(order.length * 3);
  let lastClear = 0;
  for (let i = 0; i < order.length; i++) {
    plte[i * 3] = order[i].r;
    plte[i * 3 + 1] = order[i].g;
    plte[i * 3 + 2] = order[i].b;
    if (order[i].a !== 255) lastClear = i + 1;
  }
  const trns = lastClear === 0 ? null : Uint8Array.from(order.slice(0, lastClear), (c) => c.a);
  const n = rgba.length >>> 2;
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = slot.get(words[i]);
  return { colourType: 3, samples: indices, bpp: 1, plte, trns };
}

// The channel samples for a colour type, copied straight from the RGBA
// pixels: nothing is rewritten, so what the decoder returns is exactly
// what went in.
function buildSamples(rgba, colourType) {
  const n = rgba.length >>> 2;
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  if (colourType === 6) {
    const out = new Uint8Array(n * 4);
    for (let i = 0; i < n; i++) {
      const w = words[i];
      out[i * 4] = w & 0xff;
      out[i * 4 + 1] = (w >>> 8) & 0xff;
      out[i * 4 + 2] = (w >>> 16) & 0xff;
      out[i * 4 + 3] = (w >>> 24) & 0xff;
    }
    return out;
  }
  if (colourType === 2) {
    const out = new Uint8Array(n * 3);
    for (let i = 0; i < n; i++) {
      const w = words[i];
      out[i * 3] = w & 0xff;
      out[i * 3 + 1] = (w >>> 8) & 0xff;
      out[i * 3 + 2] = (w >>> 16) & 0xff;
    }
    return out;
  }
  if (colourType === 4) {
    const out = new Uint8Array(n * 2);
    for (let i = 0; i < n; i++) {
      const w = words[i];
      out[i * 2] = w & 0xff;
      out[i * 2 + 1] = (w >>> 24) & 0xff;
    }
    return out;
  }
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[i] = words[i] & 0xff;
  return out;
}

// ---------------------------------------------------------------------------
// PNG row filters and the plans that choose one per row.
// ---------------------------------------------------------------------------

function filterOneRow(row, prev, bpp, type) {
  const out = new Uint8Array(row.length);
  if (type === 0) {
    out.set(row);
  } else if (type === 1) {
    for (let i = 0; i < row.length; i++) out[i] = row[i] - (i >= bpp ? row[i - bpp] : 0);
  } else if (type === 2) {
    if (prev) {
      for (let i = 0; i < row.length; i++) out[i] = row[i] - prev[i];
    } else out.set(row);
  } else if (type === 3) {
    for (let i = 0; i < row.length; i++) {
      out[i] = row[i] - (((i >= bpp ? row[i - bpp] : 0) + (prev ? prev[i] : 0)) >> 1);
    }
  } else {
    for (let i = 0; i < row.length; i++) {
      const a = i >= bpp ? row[i - bpp] : 0;
      const b = prev ? prev[i] : 0;
      const c = prev && i >= bpp ? prev[i - bpp] : 0;
      out[i] = row[i] - paethPredict(a, b, c);
    }
  }
  return out;
}

// Sum of the filtered bytes read as signed values, absolute value of the
// total: the cheapest heuristic, and a weak one (cancellation hides cost).
function signedTotal(bytes) {
  let s = 0;
  for (let i = 0; i < bytes.length; i++) s += bytes[i] < 128 ? bytes[i] : bytes[i] - 256;
  return s;
}

// Sum of the absolute values of the filtered bytes read as signed values:
// the classic minimum-absolute-difference heuristic, far steadier than the
// signed total.
function absTotal(bytes) {
  let s = 0;
  for (let i = 0; i < bytes.length; i++) {
    const v = bytes[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

// How many distinct adjacent byte pairs a filtered row holds: fewer pairs
// means the deflater's dictionary has less to learn.
function pairCount(row) {
  const set = new Set();
  for (let i = 0; i + 1 < row.length; i++) set.add((row[i] << 8) | row[i + 1]);
  return set.size;
}

// Filter every row of a form's samples under one plan. The brute plan
// weighs each row by a real level-4 deflate of the row against the
// filtered bytes already emitted, which is the stream the final deflater
// actually sees.
function filterStream(samples, width, height, bpp, plan) {
  const stride = width * bpp;
  const out = new Uint8Array(height * (stride + 1));
  let prev = null;
  for (let y = 0; y < height; y++) {
    const row = samples.subarray(y * stride, (y + 1) * stride);
    const o = y * (stride + 1);
    const cands = [0, 1, 2, 3, 4].map((t) => filterOneRow(row, prev, bpp, t));
    let pick = 0;
    if (typeof plan === 'number') {
      pick = plan;
    } else if (plan === 'minsum') {
      let best = Infinity;
      for (let t = 0; t < 5; t++) {
        const s = Math.abs(signedTotal(cands[t]));
        if (s < best) {
          best = s;
          pick = t;
        }
      }
    } else if (plan === 'minabs') {
      let best = Infinity;
      for (let t = 0; t < 5; t++) {
        const s = absTotal(cands[t]);
        if (s < best) {
          best = s;
          pick = t;
        }
      }
    } else if (plan === 'pairs') {
      let best = Infinity;
      for (let t = 0; t < 5; t++) {
        const p = pairCount(cands[t]);
        if (p < best) {
          best = p;
          pick = t;
        }
      }
    } else if (plan === 'brute') {
      const dict = out.subarray(Math.max(0, o - 32768), o);
      let best = Infinity;
      for (let t = 0; t < 5; t++) {
        const b = deflateSync(cands[t], { level: 4, dictionary: dict }).length;
        if (b < best) {
          best = b;
          pick = t;
        }
      }
    } else {
      throw new Error(`unknown filter plan ${String(plan)}`);
    }
    out[o] = pick;
    out.set(cands[pick], o + 1);
    prev = row;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Screening: every form the picture can take, every plan worth trying.
// ---------------------------------------------------------------------------

const CHANNEL_PLANS = [0, 1, 2, 3, 4, 'minabs', 'brute'];
const PALETTE_PLANS = [0, 'minabs', 'brute'];

function screenForms(rgba, width, height) {
  const info = analyse(rgba);
  const forms = [];
  // Palette forms only pay when the picture is not already grey: a grey
  // picture's own grey form carries the same bytes without the PLTE.
  if (!info.grey) {
    const byCount = buildPalette(rgba, info.colours, false);
    if (byCount !== null) forms.push({ ...byCount, plans: PALETTE_PLANS });
    const byLight = buildPalette(rgba, info.colours, true);
    if (byLight !== null) forms.push({ ...byLight, plans: PALETTE_PLANS });
  }
  // A palette form carries the picture in one byte a pixel where a channel
  // form needs three or four, so when one exists the channel forms cannot
  // win: skip screening them.
  if (forms.length > 0) return weighForms(forms, width, height);
  if (info.grey) {
    const ct = info.opaque ? 0 : 4;
    forms.push({
      colourType: ct,
      samples: buildSamples(rgba, ct),
      bpp: ct === 0 ? 1 : 2,
      plte: null,
      trns: null,
      plans: CHANNEL_PLANS,
    });
    // A grey picture with binary alpha and one transparent grey can ride
    // colour type 0 with a tRNS key instead of carrying an alpha channel.
    if (!info.opaque && !info.halfAlpha && info.transKeyRgb !== null) {
      const key = info.transKeyRgb >> 16;
      forms.push({
        colourType: 0,
        samples: buildSamples(rgba, 0),
        bpp: 1,
        plte: null,
        trns: Uint8Array.of(0, key),
        plans: CHANNEL_PLANS,
      });
    }
    return weighForms(forms, width, height);
  }
  if (info.opaque) {
    forms.push({
      colourType: 2,
      samples: buildSamples(rgba, 2),
      bpp: 3,
      plte: null,
      trns: null,
      plans: CHANNEL_PLANS,
    });
    return weighForms(forms, width, height);
  }
  // Colour with transparency: RGBA, or RGB with a tRNS key when every
  // transparent pixel shares one colour and no pixel is half transparent.
  if (!info.halfAlpha && info.transKeyRgb !== null) {
    const key = info.transKeyRgb;
    forms.push({
      colourType: 2,
      samples: buildSamples(rgba, 2),
      bpp: 3,
      plte: null,
      trns: Uint8Array.of(0, (key >> 16) & 0xff, 0, (key >> 8) & 0xff, 0, key & 0xff),
      plans: CHANNEL_PLANS,
    });
  }
  forms.push({
    colourType: 6,
    samples: buildSamples(rgba, 6),
    bpp: 4,
    plte: null,
    trns: null,
    plans: CHANNEL_PLANS,
  });
  return weighForms(forms, width, height);
}

// Weigh every form under every plan by a real level-6 deflate (plus the
// palette and tRNS chunks the form costs) and keep the smallest.
function weighForms(forms, width, height) {
  let best = null;
  for (const form of forms) {
    const overhead = (form.plte ? 12 + form.plte.length : 0) + (form.trns ? 12 + form.trns.length : 0);
    for (const plan of form.plans) {
      const data = filterStream(form.samples, width, height, form.bpp, plan);
      const bytes = deflateSync(data, { level: 6, memLevel: 8 }).length + overhead;
      if (best === null || bytes < best.bytes) best = { data, bytes, form, plan };
    }
  }
  return best;
}

// ---------------------------------------------------------------------------
// Deflate: optimal-parsing compressor, written from scratch.
//
//   - Hash-chain longest matches (3-byte hash, 32 KiB window). Each
//     position's search starts from the match the previous position
//     found: stepping forward can only shrink that match by one, so a
//     long match in hand prunes the chain hard, and a good match cuts
//     the chain shorter still.
//   - Dynamic-programming parse: the cheapest run of literals and
//     matches under the real Huffman costs. Only the longest length in
//     each length-symbol bucket can be optimal (same bits, more data
//     covered), so only those are scored. The parse runs twice, the
//     second priced by the code lengths the first parse produced.
//   - Optimal block splitting: the symbol stream is cut where a fresh
//     Huffman table pays for itself. Short or narrow blocks fall back
//     to a fixed Huffman block.
//   - Length-limited Huffman lengths by package-merge, then canonical
//     codes.
// ---------------------------------------------------------------------------

function huffmanLengths(freqs, maxLen) {
  const n = freqs.length;
  const lens = new Uint8Array(n);
  const present = [];
  for (let i = 0; i < n; i++) if (freqs[i] > 0) present.push(i);
  if (present.length === 0) return lens;
  if (present.length === 1) {
    lens[present[0]] = 1;
    return lens;
  }
  const items = present
    .map((s) => ({ w: freqs[s], syms: [s] }))
    .sort((a, b) => a.w - b.w || a.syms[0] - b.syms[0]);
  let prev = items;
  for (let level = 1; level < maxLen; level++) {
    const packaged = [];
    for (let i = 0; i + 1 < prev.length; i += 2) {
      packaged.push({ w: prev[i].w + prev[i + 1].w, syms: prev[i].syms.concat(prev[i + 1].syms) });
    }
    if (prev.length % 2 === 1) packaged.push(prev[prev.length - 1]);
    const merged = [];
    let a = 0;
    let b = 0;
    while (a < packaged.length && b < items.length) {
      if (packaged[a].w <= items[b].w) merged.push(packaged[a++]);
      else merged.push(items[b++]);
    }
    while (a < packaged.length) merged.push(packaged[a++]);
    while (b < items.length) merged.push(items[b++]);
    prev = merged;
  }
  const take = 2 * present.length - 2;
  for (let i = 0; i < take && i < prev.length; i++) {
    for (const s of prev[i].syms) lens[s]++;
  }
  return lens;
}

function canonicalCodes(lengths) {
  const n = lengths.length;
  const codes = new Uint32Array(n);
  const blCount = new Uint16Array(16);
  for (let i = 0; i < n; i++) blCount[lengths[i]]++;
  blCount[0] = 0;
  const nextCode = new Uint32Array(16);
  let code = 0;
  for (let bits = 1; bits <= 15; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  for (let i = 0; i < n; i++) {
    const len = lengths[i];
    if (len !== 0) {
      codes[i] = nextCode[len];
      nextCode[len]++;
    }
  }
  return codes;
}

// Huffman codes are written most-significant bit first, so reverse each
// code's bits before packing.
function reversedCodes(codes, lengths) {
  const out = new Uint32Array(codes.length);
  for (let i = 0; i < codes.length; i++) {
    let c = codes[i];
    let r = 0;
    for (let b = 0; b < lengths[i]; b++) {
      r = (r << 1) | (c & 1);
      c >>= 1;
    }
    out[i] = r;
  }
  return out;
}

class BitPacker {
  constructor() {
    this.bytes = [];
    this.acc = 0;
    this.nbits = 0;
  }
  put(value, count) {
    this.acc |= (value & ((1 << count) - 1)) << this.nbits;
    this.nbits += count;
    while (this.nbits >= 8) {
      this.bytes.push(this.acc & 0xff);
      this.acc >>>= 8;
      this.nbits -= 8;
    }
  }
  finish() {
    if (this.nbits > 0) this.bytes.push(this.acc & 0xff);
    this.acc = 0;
    this.nbits = 0;
    return Uint8Array.from(this.bytes);
  }
}

// Longest match at every position. Returns { lens, dists }.
//
// The chain is walked nearest-first, so the match a position keeps is the
// longest among its recent occurrences: near matches win over far ones of
// nearly the same length, which is what the parse prices best. Nothing is
// seeded from the previous position: a match carried forward would pin the
// distance of the run it came from, and the parse would lose the nearer
// matches the chain would have found.
//
// `capLevel` shortens the walk once a good match is already in hand: 0
// is the full walk, 1 caps it once a strong match is found, 2 caps it
// sooner still. Small filtered streams take the full walk, medium ones
// the looser cap, and the biggest ones the tightest, so the whole set
// stays inside its wall budget.
function findMatches(data, capLevel) {
  const n = data.length;
  const lens = new Uint16Array(n);
  const dists = new Int32Array(n);
  const head = new Int32Array(1 << 17).fill(-1);
  const prev = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    if (i + 3 > n) {
      lens[i] = 0;
      dists[i] = 0;
      prev[i] = -1;
      continue;
    }
    const h = Math.imul((data[i] << 16) | (data[i + 1] << 8) | data[i + 2], 2654435761) >>> 15;
    let cand = head[h];
    prev[i] = cand;
    head[h] = i;
    const maxLen = n - i < 258 ? n - i : 258;
    if (maxLen < 3) {
      lens[i] = 0;
      dists[i] = 0;
      continue;
    }
    let bestLen = 0;
    let bestDist = 0;
    let chain = 1024;
    const limit = i - 32768;
    while (cand > limit && cand >= 0 && chain-- > 0) {
      // A candidate that differs at the byte that would beat the best
      // length cannot beat it: its match is at most that long.
      if (data[cand + bestLen] !== data[i + bestLen]) {
        cand = prev[cand];
        continue;
      }
      let l = 0;
      while (l < maxLen && data[cand + l] === data[i + l]) l++;
      if (l > bestLen) {
        bestLen = l;
        bestDist = i - cand;
        if (l >= maxLen) break;
        if (capLevel === 1) {
          if (l >= 200) chain = Math.min(chain, 8);
          else if (l >= 128) chain = Math.min(chain, 32);
          else if (l >= 64) chain = Math.min(chain, 128);
        } else if (capLevel === 2) {
          if (l >= 128) chain = Math.min(chain, 6);
          else if (l >= 32) chain = Math.min(chain, 24);
          else if (l >= 16) chain = Math.min(chain, 96);
        }
      }
      cand = prev[cand];
    }
    lens[i] = bestLen >= 3 ? bestLen : 0;
    dists[i] = bestLen >= 3 ? bestDist : 0;
  }
  return { lens, dists };
}

// Per-symbol bit costs under one pair of code lengths.
function priceTables(litLens, distLens) {
  const litCost = new Float64Array(256);
  for (let i = 0; i < 256; i++) litCost[i] = litLens[i];
  const lenCost = new Float64Array(259);
  for (let l = 3; l <= 258; l++) {
    const s = LEN_SYM[l];
    lenCost[l] = litLens[s] + LEN_EXTRA[s - 257];
  }
  const distCost = new Float64Array(30);
  for (let s = 0; s < 30; s++) distCost[s] = distLens[s] + DIST_EXTRA[s];
  return { litCost, lenCost, distCost };
}

// Cheapest parse into literals and matches, as flat typed arrays:
// kind 0 = literal (lit holds the byte), kind 1 = match (len, dist).
function optimalParse(data, lens, dists, litCost, lenCost, distCost) {
  const n = data.length;
  const costs = new Float64Array(n + 1);
  costs.fill(Infinity);
  costs[0] = 0;
  const from = new Int32Array(n + 1).fill(-1);
  const takeLen = new Uint16Array(n + 1);
  const takeDist = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    const base = costs[i];
    if (base === Infinity) continue;
    const lc = base + litCost[data[i]];
    if (lc < costs[i + 1]) {
      costs[i + 1] = lc;
      from[i + 1] = i;
      takeLen[i + 1] = 0;
      takeDist[i + 1] = 0;
    }
    const mlen = lens[i];
    if (mlen >= 3) {
      const d = dists[i];
      const dc = distCost[DIST_SYM[d]];
      const cap = mlen < n - i ? mlen : n - i;
      let len = cap;
      while (len >= 3) {
        const j = i + len;
        const c = base + dc + lenCost[len];
        if (c < costs[j]) {
          costs[j] = c;
          from[j] = i;
          takeLen[j] = len;
          takeDist[j] = d;
        }
        if (len === 3) break;
        len--;
        while (len > 3 && LEN_SYM[len] === LEN_SYM[len + 1]) len--;
      }
    }
  }
  let count = 0;
  for (let pos = n; pos > 0; pos = from[pos]) count++;
  const kind = new Uint8Array(count);
  const lit = new Uint8Array(count);
  const mlen = new Uint16Array(count);
  const mdist = new Int32Array(count);
  let at = count - 1;
  for (let pos = n; pos > 0; pos = from[pos]) {
    const f = from[pos];
    const l = takeLen[pos];
    if (l === 0) {
      kind[at] = 0;
      lit[at] = data[f];
    } else {
      kind[at] = 1;
      mlen[at] = l;
      mdist[at] = takeDist[pos];
    }
    at--;
  }
  return { kind, lit, mlen, mdist, count };
}

function symbolCounts(syms, i0, i1) {
  const litFreq = new Uint32Array(288);
  const distFreq = new Uint32Array(32);
  for (let k = i0; k < i1; k++) {
    if (syms.kind[k] === 0) litFreq[syms.lit[k]]++;
    else {
      litFreq[LEN_SYM[syms.mlen[k]]]++;
      distFreq[DIST_SYM[syms.mdist[k]]]++;
    }
  }
  litFreq[256] = 1;
  return { litFreq, distFreq };
}

// Run-length encode a code-length sequence for a dynamic header: 16
// repeats the previous length 3-6 times, 17 repeats 0 for 3-10, 18
// repeats 0 for 11-138.
function rleCodeLengths(lens) {
  const out = [];
  let i = 0;
  while (i < lens.length) {
    const v = lens[i];
    if (v === 0) {
      let run = 0;
      while (i + run < lens.length && lens[i + run] === 0 && run < 138) run++;
      while (run >= 11) {
        const take = run < 138 ? run : 138;
        out.push({ sym: 18, extra: take - 11, extraBits: 7 });
        i += take;
        run -= take;
      }
      if (run >= 3) {
        out.push({ sym: 17, extra: run - 3, extraBits: 3 });
        i += run;
        run = 0;
      }
      while (run-- > 0) {
        out.push({ sym: 0, extra: 0, extraBits: 0 });
        i++;
      }
    } else {
      out.push({ sym: v, extra: 0, extraBits: 0 });
      i++;
      let run = 0;
      while (i + run < lens.length && lens[i + run] === v) run++;
      i += run;
      while (run >= 3) {
        const take = run < 6 ? run : 6;
        out.push({ sym: 16, extra: take - 3, extraBits: 2 });
        run -= take;
      }
      while (run-- > 0) out.push({ sym: v, extra: 0, extraBits: 0 });
    }
  }
  return out;
}

function trimToLastUsed(freqs, lengths) {
  let last = freqs.length - 1;
  while (last > 0 && freqs[last] === 0) last--;
  return { lens: lengths.subarray(0, last + 1), count: last + 1 };
}

// Bit cost of a dynamic header for the tables of one block.
function headerBitCost(litLens, distLens, litFreq, distFreq) {
  const lt = trimToLastUsed(litFreq, litLens);
  const dt = trimToLastUsed(distFreq, distLens);
  let hlit = lt.count;
  while (hlit > 257 && lt.lens[hlit - 1] === 0) hlit--;
  let hdist = dt.count;
  while (hdist > 1 && dt.lens[hdist - 1] === 0) hdist--;
  const all = new Uint8Array(hlit + hdist);
  all.set(lt.lens.subarray(0, hlit));
  all.set(dt.lens.subarray(0, hdist), hlit);
  const rle = rleCodeLengths(all);
  const clFreq = new Uint32Array(19);
  for (const e of rle) clFreq[e.sym]++;
  const clLens = huffmanLengths(clFreq, 7);
  let hclen = 19;
  while (hclen > 4 && clLens[CLC_ORDER[hclen - 1]] === 0) hclen--;
  let bits = 3 + 5 + 5 + 4 + hclen * 3;
  for (const e of rle) bits += clLens[e.sym] + e.extraBits;
  return bits;
}

// Bits of one symbol run under its own best tables (header excluded).
function runDataBits(syms, i0, i1) {
  const { litFreq, distFreq } = symbolCounts(syms, i0, i1);
  const ll = huffmanLengths(litFreq, 15);
  const dl = huffmanLengths(distFreq, 15);
  let bits = 0;
  for (let k = i0; k < i1; k++) {
    if (syms.kind[k] === 0) {
      bits += ll[syms.lit[k]];
    } else {
      const ls = LEN_SYM[syms.mlen[k]];
      const ds = DIST_SYM[syms.mdist[k]];
      bits += ll[ls] + LEN_EXTRA[ls - 257] + dl[ds] + DIST_EXTRA[ds];
    }
  }
  bits += ll[256];
  return bits;
}

// Split the symbol stream where a fresh Huffman table pays for itself.
// Candidate cuts sit on a grid; the cheapest path through it wins.
function splitStream(syms, step = 4000, maxRun = 40000, headerBits = 1000) {
  const n = syms.count;
  const cuts = [];
  for (let i = 0; i <= n; i += step) cuts.push(i);
  if (cuts[cuts.length - 1] !== n) cuts.push(n);
  const c = cuts.length;
  const cost = new Float64Array(c).fill(Infinity);
  const prevIdx = new Int32Array(c).fill(-1);
  cost[0] = 0;
  for (let a = 0; a < c; a++) {
    if (cost[a] === Infinity) continue;
    for (let b = a + 1; b < c && cuts[b] - cuts[a] <= maxRun; b++) {
      const sc = runDataBits(syms, cuts[a], cuts[b]) + headerBits;
      if (cost[a] + sc < cost[b]) {
        cost[b] = cost[a] + sc;
        prevIdx[b] = a;
      }
    }
  }
  const spans = [];
  let idx = c - 1;
  while (idx > 0) {
    spans.push([cuts[prevIdx[idx]], cuts[idx]]);
    idx = prevIdx[idx];
  }
  spans.reverse();
  return spans;
}

// The fixed Huffman tables the standard pins down.
let fixedLitLensCache = null;
let fixedDistLensCache = null;
let fixedLitCodesCache = null;
let fixedDistCodesCache = null;
function fixedLitLens() {
  if (!fixedLitLensCache) {
    fixedLitLensCache = new Uint8Array(288);
    for (let i = 0; i < 144; i++) fixedLitLensCache[i] = 8;
    for (let i = 144; i < 256; i++) fixedLitLensCache[i] = 9;
    for (let i = 256; i < 280; i++) fixedLitLensCache[i] = 7;
    for (let i = 280; i < 288; i++) fixedLitLensCache[i] = 8;
  }
  return fixedLitLensCache;
}
function fixedDistLens() {
  if (!fixedDistLensCache) fixedDistLensCache = new Uint8Array(32).fill(5);
  return fixedDistLensCache;
}
function fixedLitCodes() {
  if (!fixedLitCodesCache) fixedLitCodesCache = reversedCodes(canonicalCodes(fixedLitLens()), fixedLitLens());
  return fixedLitCodesCache;
}
function fixedDistCodes() {
  if (!fixedDistCodesCache) fixedDistCodesCache = reversedCodes(canonicalCodes(fixedDistLens()), fixedDistLens());
  return fixedDistCodesCache;
}

function writeDynamicHeader(w, last, litLens, distLens, litFreq, distFreq) {
  const lt = trimToLastUsed(litFreq, litLens);
  const dt = trimToLastUsed(distFreq, distLens);
  let hlit = lt.count;
  while (hlit > 257 && lt.lens[hlit - 1] === 0) hlit--;
  let hdist = dt.count;
  while (hdist > 1 && dt.lens[hdist - 1] === 0) hdist--;
  const all = new Uint8Array(hlit + hdist);
  all.set(lt.lens.subarray(0, hlit));
  all.set(dt.lens.subarray(0, hdist), hlit);
  const rle = rleCodeLengths(all);
  const clFreq = new Uint32Array(19);
  for (const e of rle) clFreq[e.sym]++;
  const clLens = huffmanLengths(clFreq, 7);
  const clCodes = reversedCodes(canonicalCodes(clLens), clLens);
  let hclen = 19;
  while (hclen > 4 && clLens[CLC_ORDER[hclen - 1]] === 0) hclen--;
  w.put(last ? 1 : 0, 1);
  w.put(2, 2);
  w.put(hlit - 257, 5);
  w.put(hdist - 1, 5);
  w.put(hclen - 4, 4);
  for (let i = 0; i < hclen; i++) w.put(clLens[CLC_ORDER[i]], 3);
  for (const e of rle) {
    w.put(clCodes[e.sym], clLens[e.sym]);
    if (e.extraBits) w.put(e.extra, e.extraBits);
  }
  return { litLens: lt.lens, distLens: dt.lens };
}

function writeSymbols(w, syms, i0, i1, litCodes, litLens, distCodes, distLens) {
  for (let k = i0; k < i1; k++) {
    if (syms.kind[k] === 0) {
      w.put(litCodes[syms.lit[k]], litLens[syms.lit[k]]);
    } else {
      const ls = LEN_SYM[syms.mlen[k]];
      const ds = DIST_SYM[syms.mdist[k]];
      w.put(litCodes[ls], litLens[ls]);
      if (LEN_EXTRA[ls - 257] > 0) w.put(syms.mlen[k] - LEN_BASE[ls - 257], LEN_EXTRA[ls - 257]);
      w.put(distCodes[ds], distLens[ds]);
      if (DIST_EXTRA[ds] > 0) w.put(syms.mdist[k] - DIST_BASE[ds], DIST_EXTRA[ds]);
    }
  }
  w.put(litCodes[256], litLens[256]);
}

// Compress one filtered byte string to a raw deflate stream. The chain
// walk is tiered by size: full for small streams, loosely capped for
// medium ones, tightly capped for the biggest.
function zdeflate(data, rounds) {
  const capLevel = data.length <= 1000000 ? 0 : data.length <= 3000000 ? 1 : 2;
  const { lens, dists } = findMatches(data, capLevel);
  let syms;
  let priced = priceTables(fixedLitLens(), fixedDistLens());
  for (let it = 0; it < rounds; it++) {
    syms = optimalParse(data, lens, dists, priced.litCost, priced.lenCost, priced.distCost);
    const { litFreq, distFreq } = symbolCounts(syms, 0, syms.count);
    const litLens = huffmanLengths(litFreq, 15);
    const distLens = huffmanLengths(distFreq, 15);
    if (distFreq.every((f) => f === 0)) distLens[0] = 1;
    priced = priceTables(litLens, distLens);
  }
  const spans = splitStream(syms);
  const w = new BitPacker();
  const flLens = fixedLitLens();
  const fdLens = fixedDistLens();
  const flCodes = fixedLitCodes();
  const fdCodes = fixedDistCodes();
  for (let b = 0; b < spans.length; b++) {
    const [i0, i1] = spans[b];
    const last = b === spans.length - 1;
    const { litFreq, distFreq } = symbolCounts(syms, i0, i1);
    const ll = huffmanLengths(litFreq, 15);
    const dl = huffmanLengths(distFreq, 15);
    let fixedBits = 3;
    for (let k = i0; k < i1; k++) {
      if (syms.kind[k] === 0) {
        fixedBits += flLens[syms.lit[k]];
      } else {
        const ls = LEN_SYM[syms.mlen[k]];
        const ds = DIST_SYM[syms.mdist[k]];
        fixedBits += flLens[ls] + LEN_EXTRA[ls - 257] + fdLens[ds] + DIST_EXTRA[ds];
      }
    }
    fixedBits += flLens[256];
    const dynBits = runDataBits(syms, i0, i1) + headerBitCost(ll, dl, litFreq, distFreq);
    if (dynBits >= fixedBits) {
      w.put(last ? 1 : 0, 1);
      w.put(1, 2);
      writeSymbols(w, syms, i0, i1, flCodes, flLens, fdCodes, fdLens);
    } else {
      const { litLens: tl, distLens: td } = writeDynamicHeader(w, last, ll, dl, litFreq, distFreq);
      const litCodes = reversedCodes(canonicalCodes(tl), tl);
      const distCodes = reversedCodes(canonicalCodes(td), td);
      writeSymbols(w, syms, i0, i1, litCodes, tl, distCodes, td);
    }
  }
  return w.finish();
}

function adler32(data) {
  let a = 1;
  let b = 0;
  for (let i = 0; i < data.length; i++) {
    a = (a + data[i]) % 65521;
    b = (b + a) % 65521;
  }
  return ((b << 16) | a) >>> 0;
}

// zlib wrap around a raw deflate stream: 0x78 0x9c header, stream, Adler-32.
function zlibWrap(raw, data) {
  const out = new Uint8Array(raw.length + 6);
  out[0] = 0x78;
  out[1] = 0x9c;
  out.set(raw, 2);
  const ad = adler32(data);
  out[out.length - 4] = (ad >>> 24) & 0xff;
  out[out.length - 3] = (ad >>> 16) & 0xff;
  out[out.length - 2] = (ad >>> 8) & 0xff;
  out[out.length - 1] = ad & 0xff;
  return out;
}

// ---------------------------------------------------------------------------
// Driver: screen, compress, verify, write.
// ---------------------------------------------------------------------------

// The fallback every instance can always fall back to: RGBA, Paeth on
// every row, zlib level 9. Simple enough to be right by construction.
function encodeFallback(rgba, width, height) {
  const stride = width * 4;
  const data = new Uint8Array(height * (stride + 1));
  let prev = null;
  for (let y = 0; y < height; y++) {
    const row = rgba.subarray(y * stride, (y + 1) * stride);
    const o = y * (stride + 1);
    data[o] = 4;
    data.set(filterOneRow(row, prev, 4, 4), o + 1);
    prev = row;
  }
  const z = deflateSync(data, { level: 9, memLevel: 9 });
  return assemblePng([
    { type: 'IHDR', data: ihdrBytes(width, height, 6) },
    { type: 'IDAT', data: z },
    { type: 'IEND', data: new Uint8Array(0) },
  ]);
}

function compressInstance(rgba, width, height) {
  const win = screenForms(rgba, width, height);
  const data = win.data;
  if (process.env.DEBUG) {
    console.error(`screen: ct=${win.form.colourType} plan=${String(win.plan)} filtered=${data.length} level6=${win.bytes} plte=${win.form.plte ? win.form.plte.length : 0} trns=${win.form.trns ? win.form.trns.length : 0}`);
  }
  // Small filtered streams pay for a second pricing round; bigger ones
  // get one, so the whole set stays inside its wall budget.
  const rounds = data.length <= 1000000 ? 2 : 1;
  const raw = zdeflate(data, rounds);
  const z = zlibWrap(raw, data);
  const back = inflateSync(z);
  if (back.length !== data.length || !back.every((v, i) => v === data[i])) {
    throw new Error('deflate round-trip failed');
  }
  const form = win.form;
  const chunks = [{ type: 'IHDR', data: ihdrBytes(width, height, form.colourType) }];
  if (form.plte) chunks.push({ type: 'PLTE', data: form.plte });
  if (form.trns) chunks.push({ type: 'tRNS', data: form.trns });
  chunks.push({ type: 'IDAT', data: z });
  chunks.push({ type: 'IEND', data: new Uint8Array(0) });
  return assemblePng(chunks);
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir, { withFileTypes: true })
    .filter((e) => e.isDirectory())
    .map((e) => e.name)
    .sort();
  for (const id of ids) {
    const bytes = readFileSync(join(inputDir, id, 'image.png'));
    const img = decodePng(new Uint8Array(bytes));
    if (!img.ok) throw new Error(`${id}: ${img.why}`);
    let out;
    try {
      out = compressInstance(img.rgba, img.width, img.height);
      // End-to-end check: my own PNG must decode to the same picture.
      const check = decodePng(out);
      if (!check.ok || check.width !== img.width || check.height !== img.height || !check.rgba.every((v, i) => v === img.rgba[i])) {
        throw new Error('output PNG does not decode to the input picture');
      }
    } catch (err) {
      if (process.env.DEBUG) console.error(`${id} FALLBACK: ${err && err.message}`);
      out = encodeFallback(img.rgba, img.width, img.height);
    }
    const dir = join(outputDir, id);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'image.png'), out);
  }
}

main();
