//! Rust core for tokenforge.
//!
//! Two pieces, both mirroring the Python reference implementation exactly:
//!
//! * [`pretokenize`]: the Indic-aware split (letters keep their combining
//!   marks and zero-width joiners, digits in groups of three, GPT-2 style
//!   leading space). Returns byte ranges into the input, so nothing is copied.
//! * [`Encoder`]: byte-level BPE that applies merges lowest rank first, with a
//!   per-worker cache of already-encoded pieces and a rayon-parallel batch path.
//!
//! Unicode normalisation stays in Python (`unicodedata`), so both paths see the
//! same input. The Python test suite checks that both paths give identical ids.

use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::sync::Mutex;
use unicode_general_category::{get_general_category, GeneralCategory as G};

pub const MAX_DIGITS: usize = 3;
const CACHE_LIMIT: usize = 1 << 18;

#[inline]
fn is_letter(c: char) -> bool {
    matches!(
        get_general_category(c),
        G::UppercaseLetter
            | G::LowercaseLetter
            | G::TitlecaseLetter
            | G::ModifierLetter
            | G::OtherLetter
    )
}

#[inline]
fn is_mark(c: char) -> bool {
    matches!(
        get_general_category(c),
        G::NonspacingMark | G::SpacingMark | G::EnclosingMark
    )
}

#[inline]
fn is_number(c: char) -> bool {
    matches!(
        get_general_category(c),
        G::DecimalNumber | G::LetterNumber | G::OtherNumber
    )
}

#[inline]
fn is_joiner(c: char) -> bool {
    c == '\u{200C}' || c == '\u{200D}'
}

/// Unicode White_Space, which is what Python's `str.isspace` minus the four
/// ASCII information separators comes to, and what `\s` matches in a regex.
#[inline]
fn is_space(c: char) -> bool {
    c.is_whitespace()
}

const CONTRACTIONS: [&str; 7] = ["s", "t", "re", "ve", "m", "ll", "d"];

/// Length in bytes of a contraction starting at `chars[i]` (which is `'`).
fn contraction_len(chars: &[(usize, char)], i: usize) -> usize {
    'outer: for tail in CONTRACTIONS.iter() {
        for (k, want) in tail.chars().enumerate() {
            match chars.get(i + 1 + k) {
                Some(&(_, c)) if c.is_ascii() && c.to_ascii_lowercase() == want => {}
                _ => continue 'outer,
            }
        }
        return 1 + tail.len();
    }
    0
}

/// Split `text` into pieces; returns `(start, end)` byte offsets.
pub fn pretokenize(text: &str) -> Vec<(usize, usize)> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let byte_at = |i: usize| if i < n { chars[i].0 } else { text.len() };
    let mut pieces = Vec::with_capacity(n / 3 + 1);
    let mut i = 0;
    let mut pending_space = false;

    while i < n {
        let ch = chars[i].1;
        if is_space(ch) {
            let mut j = i;
            while j < n && is_space(chars[j].1) {
                j += 1;
            }
            if j >= n {
                pieces.push((byte_at(i), byte_at(j)));
                i = j;
                continue;
            }
            if chars[j - 1].1 == ' ' {
                if j - i > 1 {
                    pieces.push((byte_at(i), byte_at(j - 1)));
                }
                pending_space = true;
            } else {
                pieces.push((byte_at(i), byte_at(j)));
            }
            i = j;
            continue;
        }

        let start = i;
        let clen = if ch == '\'' {
            contraction_len(&chars, i)
        } else {
            0
        };
        if clen > 0 {
            i += clen;
        } else if is_letter(ch) {
            while i < n && is_letter(chars[i].1) {
                i += 1;
                while i < n && (is_mark(chars[i].1) || is_joiner(chars[i].1)) {
                    i += 1;
                }
            }
        } else if is_number(ch) {
            let stop = i + MAX_DIGITS;
            while i < n && i < stop && is_number(chars[i].1) {
                i += 1;
            }
            while i < n && is_mark(chars[i].1) {
                i += 1;
            }
        } else {
            while i < n {
                let c = chars[i].1;
                if is_space(c) || is_letter(c) || is_number(c) {
                    break;
                }
                i += 1;
            }
        }
        if i == start {
            i += 1;
        }
        let mut begin = byte_at(start);
        if pending_space {
            begin -= 1; // the single ASCII space before this piece
            pending_space = false;
        }
        pieces.push((begin, byte_at(i)));
    }
    pieces
}

/// Byte-level BPE encoder over a fixed merge table.
pub struct Bpe {
    /// (left, right) -> merged id; a lower id is a higher-priority merge.
    merges: FxHashMap<(u32, u32), u32>,
}

impl Bpe {
    pub fn new(merges: &[(u32, u32)]) -> Self {
        let mut map = FxHashMap::default();
        map.reserve(merges.len());
        for (rank, &pair) in merges.iter().enumerate() {
            map.insert(pair, 256 + rank as u32);
        }
        Bpe { merges: map }
    }

    /// Merge one piece, lowest rank first, exactly as the Python reference.
    pub fn bpe(&self, data: &[u8], out: &mut Vec<u32>) {
        let mut ids: Vec<u32> = data.iter().map(|&b| b as u32).collect();
        while ids.len() >= 2 {
            let mut best = u32::MAX;
            let mut at = usize::MAX;
            for k in 0..ids.len() - 1 {
                if let Some(&id) = self.merges.get(&(ids[k], ids[k + 1])) {
                    if id < best {
                        best = id;
                        at = k;
                    }
                }
            }
            if at == usize::MAX {
                break;
            }
            ids[at] = best;
            ids.remove(at + 1);
        }
        out.extend_from_slice(&ids);
    }

    pub fn encode_with_cache(
        &self,
        text: &str,
        cache: &mut FxHashMap<Box<str>, Vec<u32>>,
    ) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 4 + 1);
        for (s, e) in pretokenize(text) {
            let piece = &text[s..e];
            if let Some(ids) = cache.get(piece) {
                out.extend_from_slice(ids);
                continue;
            }
            let mut ids = Vec::new();
            self.bpe(piece.as_bytes(), &mut ids);
            out.extend_from_slice(&ids);
            if cache.len() >= CACHE_LIMIT {
                cache.clear();
            }
            cache.insert(piece.into(), ids);
        }
        out
    }

    pub fn encode_batch(&self, texts: &[String]) -> Vec<Vec<u32>> {
        texts
            .par_iter()
            .map_init(FxHashMap::default, |cache, t| {
                self.encode_with_cache(t, cache)
            })
            .collect()
    }
}

type Cache = FxHashMap<Box<str>, Vec<u32>>;

/// Thread-safe encoder. Single-text calls share one cache; batch calls give
/// every rayon worker its own cache that lives as long as the encoder, so
/// repeated batches stay warm and workers never contend for a lock.
pub struct Encoder {
    bpe: Bpe,
    cache: Mutex<Cache>,
    worker_caches: Vec<Mutex<Cache>>,
}

impl Encoder {
    pub fn new(merges: &[(u32, u32)]) -> Self {
        let workers = rayon::current_num_threads().max(1);
        Encoder {
            bpe: Bpe::new(merges),
            cache: Mutex::new(FxHashMap::default()),
            worker_caches: (0..workers)
                .map(|_| Mutex::new(FxHashMap::default()))
                .collect(),
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        match self.cache.try_lock() {
            Ok(mut cache) => self.bpe.encode_with_cache(text, &mut cache),
            // Another thread holds the cache: encode without it rather than wait.
            Err(_) => self.bpe.encode_with_cache(text, &mut FxHashMap::default()),
        }
    }

    pub fn encode_batch(&self, texts: &[String]) -> Vec<Vec<u32>> {
        texts
            .par_iter()
            .map(|t| {
                let slot = rayon::current_thread_index().and_then(|i| self.worker_caches.get(i));
                match slot.map(|m| m.try_lock()) {
                    Some(Ok(mut cache)) => self.bpe.encode_with_cache(t, &mut cache),
                    _ => self.bpe.encode_with_cache(t, &mut FxHashMap::default()),
                }
            })
            .collect()
    }
}

#[cfg(feature = "python")]
mod python {
    use super::*;
    use pyo3::prelude::*;

    #[pyclass(name = "Encoder", frozen)]
    struct PyEncoder {
        inner: Encoder,
    }

    #[pymethods]
    impl PyEncoder {
        #[new]
        fn new(merges: Vec<(u32, u32)>) -> Self {
            PyEncoder {
                inner: Encoder::new(&merges),
            }
        }

        /// Encode one (already normalised) string to ids. Releases the GIL.
        fn encode(&self, py: Python<'_>, text: &str) -> Vec<u32> {
            py.allow_threads(|| self.inner.encode(text))
        }

        /// Encode many strings in parallel on every core. Releases the GIL.
        fn encode_batch(&self, py: Python<'_>, texts: Vec<String>) -> Vec<Vec<u32>> {
            py.allow_threads(|| self.inner.encode_batch(&texts))
        }
    }

    /// The pre-tokenisation of `text`, for parity tests against Python.
    #[pyfunction]
    #[pyo3(name = "pretokenize")]
    fn py_pretokenize(text: &str) -> Vec<&str> {
        super::pretokenize(text)
            .into_iter()
            .map(|(s, e)| &text[s..e])
            .collect()
    }

    #[pymodule]
    fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<PyEncoder>()?;
        m.add_function(wrap_pyfunction!(py_pretokenize, m)?)?;
        m.add("MAX_DIGITS", MAX_DIGITS)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(t: &str) -> Vec<&str> {
        pretokenize(t).into_iter().map(|(s, e)| &t[s..e]).collect()
    }

    #[test]
    fn pieces_rebuild_text() {
        for t in [
            "",
            "  ",
            "hello world",
            "a  b",
            "नमस्ते दुनिया",
            "trail \t ",
            "I'll 2026",
        ] {
            assert_eq!(split(t).concat(), t);
        }
    }

    #[test]
    fn indic_rules() {
        assert_eq!(split("कि"), vec!["कि"]);
        assert_eq!(split("क्\u{200d}ष"), vec!["क्\u{200d}ष"]);
        assert_eq!(split("12345678"), vec!["123", "456", "78"]);
        assert_eq!(split("hello world"), vec!["hello", " world"]);
        assert_eq!(split("a\n b"), vec!["a", "\n", " b"]);
        assert_eq!(split("'ſ"), vec!["'", "ſ"]);
    }

    #[test]
    fn bpe_merges_lowest_rank_first() {
        // 256 = (a, b), 257 = (256, c)
        let bpe = Bpe::new(&[(97, 98), (256, 99)]);
        let mut out = Vec::new();
        bpe.bpe(b"abcab", &mut out);
        assert_eq!(out, vec![257, 256]);
    }
}
