//! Per-sequence, token-major CPU history. This is a private runtime layout,
//! independent of GGUF weights and of the Vulkan Q4_64 cache.
//! Each token stores one packed key row followed by one packed value row.
//! A final short block stores only the bits it uses.

use crate::math;
use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

const BLOCK: usize = 32;
pub(crate) const PAGE_TOKENS: usize = 64;
// Table handle, byte-vector header and the strong and weak reference counters.
pub(crate) const PAGE_OVERHEAD: usize = std::mem::size_of::<Arc<Vec<u8>>>()
    + std::mem::size_of::<Vec<u8>>() + 2 * std::mem::size_of::<usize>();

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum Format {
    #[default]
    F32,
    Q8,
    Q4,
    Q3,
    PagedF32,
    PagedQ8,
    PagedQ4,
    PagedQ3,
}

impl Format {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
            Self::Q3 => "q3",
            Self::PagedF32 => "paged-f32",
            Self::PagedQ8 => "paged-q8",
            Self::PagedQ4 => "paged-q4",
            Self::PagedQ3 => "paged-q3",
        }
    }

    pub(crate) fn paged(self) -> bool {
        matches!(self, Self::PagedF32 | Self::PagedQ8 | Self::PagedQ4 | Self::PagedQ3)
    }

    fn bits(self) -> usize {
        match self {
            Self::F32 | Self::PagedF32 => 32,
            Self::Q8 | Self::PagedQ8 => 8,
            Self::Q4 | Self::PagedQ4 => 4,
            Self::Q3 | Self::PagedQ3 => 3,
        }
    }

    fn header(self) -> usize {
        match self {
            Self::F32 | Self::PagedF32 => 0,
            Self::Q8 | Self::PagedQ8 => 4, // F32 scale, signed byte codes
            Self::Q4 | Self::Q3 | Self::PagedQ4 | Self::PagedQ3 => 8, // F32 scale and offset
        }
    }

    fn block_bytes(self) -> usize {
        self.header() + BLOCK * self.bits() / 8
    }

    /// Initialized bytes for a single key OR value row, including metadata.
    pub(crate) fn row_bytes(self, width: usize) -> Result<usize> {
        ensure!(width > 0, "empty host KV row");
        let full = (width / BLOCK).checked_mul(self.block_bytes()).context("host KV width overflow")?;
        let tail = width % BLOCK;
        let extra = if tail == 0 { 0 } else { self.header() + (tail * self.bits()).div_ceil(8) };
        full.checked_add(extra).filter(|&n| n <= isize::MAX as usize)
            .context("host KV row exceeds allocation range")
    }

    /// The destination is zero-initialized by append. Q3 packs across byte
    /// boundaries, including the last code of a short block.
    fn pack(self, input: &[f32], row: &mut [u8]) -> Result<()> {
        let bits = self.bits();
        if bits == 32 {
            for (value, dst) in input.iter().zip(row.chunks_exact_mut(4)) {
                dst.copy_from_slice(&value.to_le_bytes());
            }
            return Ok(());
        }
        for (src, dst) in input.chunks(BLOCK).zip(row.chunks_mut(self.block_bytes())) {
            let (header, data) = dst.split_at_mut(self.header());
            let lo = src.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let signed = bits == 8;
            let bias = if signed { 0.0 } else { lo };
            let levels = if signed { 127 } else { (1u32 << bits) - 1 };
            // Subtract in f64 so finite extrema with opposite signs do not
            // overflow before division. Preserve subnormal non-constant spans.
            let span = if signed { lo.abs().max(hi.abs()) as f64 } else { hi as f64 - lo as f64 };
            let scale = if span == 0.0 { 0.0 } else {
                ((span / levels as f64) as f32).max(f32::from_bits(1))
            };
            header[..4].copy_from_slice(&scale.to_le_bytes());
            if !signed {
                header[4..].copy_from_slice(&bias.to_le_bytes());
            }
            if scale == 0.0 {
                continue;
            }
            for (i, &x) in src.iter().enumerate() {
                let code = ((x as f64 - bias as f64) / scale as f64).round();
                let code = code.clamp(if signed { -127.0 } else { 0.0 }, levels as f64) as i32;
                ensure!((code as f32).mul_add(scale, bias).is_finite(), "host KV reconstruction overflow");
                if signed {
                    data[i] = code as i8 as u8;
                } else {
                    let offset = i * bits;
                    let byte = offset / 8;
                    let shift = offset % 8;
                    let chunk = (code as u16) << shift;
                    data[byte] |= chunk as u8;
                    if shift + bits > 8 {
                        data[byte + 1] |= (chunk >> 8) as u8;
                    }
                }
            }
        }
        Ok(())
    }

    /// Decode the requested head directly into the dot product or weighted
    /// sum. A head may start or end part-way through a quantization block.
    fn visit(self, row: &[u8], start: usize, count: usize, mut consume: impl FnMut(usize, f32)) {
        let bits = self.bits();
        if bits == 32 {
            for (j, src) in row[start * 4..(start + count) * 4].chunks_exact(4).enumerate() {
                consume(j, f32::from_le_bytes(src.try_into().unwrap()));
            }
            return;
        }
        let step = self.block_bytes();
        let mut coord = start;
        while coord < start + count {
            let block = &row[coord / BLOCK * step..];
            let (header, data) = block.split_at(self.header());
            let scale = f32::from_le_bytes(header[..4].try_into().unwrap());
            let first = coord % BLOCK;
            let n = (BLOCK - first).min(start + count - coord);
            if bits == 8 {
                for (j, &raw) in data[first..first + n].iter().enumerate() {
                    consume(coord - start + j, (raw as i8 as f32) * scale);
                }
            } else {
                let bias = f32::from_le_bytes(header[4..].try_into().unwrap());
                let mask = (1u16 << bits) - 1;
                for j in 0..n {
                    let offset = (first + j) * bits;
                    let byte = offset / 8;
                    let shift = offset % 8;
                    let mut chunk = data[byte] as u16;
                    if shift + bits > 8 {
                        chunk |= (data[byte + 1] as u16) << 8;
                    }
                    let code = ((chunk >> shift) & mask) as f32;
                    consume(coord - start + j, code.mul_add(scale, bias));
                }
            }
            coord += n;
        }
    }
}

/// Tables belong to one sequence. Only full pages can acquire more owners.
/// A rewind inside a shared page changes the logical length until the next
/// append, which obtains exclusive storage before touching any bytes.
#[derive(Debug)]
enum History {
    Flat(Vec<u8>),
    Pages(Vec<Arc<Vec<u8>>>),
}

impl History {
    #[cfg(test)]
    fn blocks(&self) -> &[Arc<Vec<u8>>] {
        let Self::Pages(pages) = self else { panic!("expected paged history") };
        pages
    }

    fn pairs(&self, stride: usize, tokens: usize) -> impl Iterator<Item = &[u8]> {
        let (flat, pages): (&[u8], &[Arc<Vec<u8>>]) = match self {
            Self::Flat(bytes) => (bytes, &[]),
            Self::Pages(pages) => (&[], pages),
        };
        flat.chunks_exact(stride)
            .chain(pages.iter().flat_map(move |page| page.chunks_exact(stride)))
            .take(tokens)
    }

    fn truncate(&mut self, tokens: usize, stride: usize) {
        match self {
            Self::Flat(bytes) => bytes.truncate(tokens * stride),
            Self::Pages(pages) => {
                pages.truncate(tokens.div_ceil(PAGE_TOKENS));
                if let Some(tail) = pages.last_mut().and_then(Arc::get_mut) {
                    tail.truncate(((tokens - 1) % PAGE_TOKENS + 1) * stride);
                }
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct Cache {
    format: Format,
    width: usize,
    row: usize,
    context: usize,
    tokens: usize,
    history: History,
}

impl Cache {
    pub(crate) fn new(format: Format, context: usize) -> Self {
        let history = if format.paged() {
            History::Pages(Vec::new())
        } else {
            History::Flat(Vec::new())
        };
        Self { format, width: 0, row: 0, context, tokens: 0, history }
    }

    #[cfg(test)]
    fn flat(&self) -> &[u8] {
        let History::Flat(bytes) = &self.history else { panic!("expected a flat cache") };
        bytes
    }

    /// Called with an empty destination after the server matches the token
    /// prefix and the sequence verifies that both owners are the same model.
    pub(crate) fn fork_pages(&mut self, source: &Self, tokens: usize) -> Result<()> {
        ensure!(self.tokens == 0 && self.context == source.context && self.format == source.format
            && tokens != 0 && tokens % PAGE_TOKENS == 0 && tokens <= source.tokens,
            "incompatible host KV page prefix");
        let (History::Pages(dst), History::Pages(src)) = (&mut self.history, &source.history)
            else { anyhow::bail!("page sharing requires paged host KV") };
        dst.try_reserve_exact(self.context.div_ceil(PAGE_TOKENS))
            .context("reserve shared host KV page table")?;
        dst.extend_from_slice(&src[..tokens / PAGE_TOKENS]);
        self.row = source.row;
        self.width = source.width;
        self.tokens = tokens;
        Ok(())
    }

    pub(crate) fn append(&mut self, keys: &[f32], values: &[f32]) -> Result<()> {
        ensure!(self.format != Format::F32, "F32 uses the ordinary host cache");
        ensure!(self.tokens < self.context, "host KV context full");
        ensure!(keys.len() == values.len() && (self.width == 0 || keys.len() == self.width),
            "host KV row width mismatch");
        let row = self.format.row_bytes(keys.len())?;
        let stride = row.checked_mul(2).context("host KV token size overflow")?;
        math::finite(keys, "host KV keys")?;
        math::finite(values, "host KV values")?;
        let bytes = match &mut self.history {
            History::Flat(bytes) => {
                bytes.try_reserve(stride).context("reserve packed host KV token")?;
                bytes
            }
            History::Pages(pages) => {
                let used = self.tokens % PAGE_TOKENS;
                let allocate = || -> Result<Vec<u8>> {
                    let count = (self.context - (self.tokens - used)).min(PAGE_TOKENS);
                    let size = count.checked_mul(stride).context("host KV page size overflow")?;
                    let mut page = Vec::new();
                    page.try_reserve_exact(size).context("reserve host KV page")?;
                    Ok(page)
                };
                if used == 0 {
                    if pages.is_empty() {
                        pages.try_reserve_exact(self.context.div_ceil(PAGE_TOKENS))
                            .context("reserve host KV page table")?;
                    }
                    pages.push(Arc::new(allocate()?));
                }
                let tail = pages.last_mut().context("missing host KV tail page")?;
                if Arc::get_mut(tail).is_none() {
                    let mut private = allocate()?;
                    private.extend_from_slice(&tail[..used * stride]);
                    *tail = Arc::new(private);
                }
                let bytes = Arc::get_mut(tail).context("host KV tail still shared")?;
                // Other owners might have dropped since the logical rewind.
                bytes.truncate(used * stride);
                bytes
            }
        };
        let base = bytes.len();
        bytes.resize(base + stride, 0);
        let (k, v) = bytes[base..].split_at_mut(row);
        if let Err(e) = self.format.pack(keys, k).and_then(|_| self.format.pack(values, v)) {
            self.history.truncate(self.tokens, stride);
            return Err(e);
        }
        self.tokens += 1;
        self.width = keys.len();
        self.row = row;
        Ok(())
    }

    pub(crate) fn truncate(&mut self, tokens: usize) {
        self.tokens = self.tokens.min(tokens);
        self.history.truncate(self.tokens, 2 * self.row);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention(
        &self, query: &[f32], tokens: usize, query_heads: usize, kv_heads: usize,
        head_dim: usize, scores: &mut Vec<f32>, out: &mut [f32],
    ) -> Result<()> {
        ensure!(
            tokens > 0 && query_heads > 0 && kv_heads > 0 && head_dim > 0
                && query_heads % kv_heads == 0 && self.row > 0
                && query_heads.checked_mul(head_dim) == Some(query.len())
                && query.len() == out.len()
                && kv_heads.checked_mul(head_dim) == Some(self.width)
                && tokens == self.tokens,
            "packed host attention: inconsistent cache/query dimensions"
        );
        math::finite(query, "packed host query")?;
        scores.try_reserve(tokens.saturating_sub(scores.len())).context("reserve packed attention scores")?;
        scores.resize(tokens, 0.0);
        let scale = (head_dim as f32).sqrt().recip();
        let group = query_heads / kv_heads;
        for (head, (q, dst)) in query.chunks_exact(head_dim).zip(out.chunks_exact_mut(head_dim)).enumerate() {
            let start = (head / group) * head_dim;
            for (score, pair) in scores.iter_mut().zip(self.history.pairs(2 * self.row, tokens)) {
                let mut dot = 0.0f32;
                self.format.visit(&pair[..self.row], start, head_dim, |j, key| dot += q[j] * key);
                *score = dot * scale;
            }
            math::softmax_in_place(scores)?;
            dst.fill(0.0);
            for (&weight, pair) in scores.iter().zip(self.history.pairs(2 * self.row, tokens)) {
                self.format.visit(&pair[self.row..], start, head_dim, |j, value| dst[j] += weight * value);
            }
        }
        math::finite(out, "packed host attention output")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PACKED: [Format; 3] = [Format::Q8, Format::Q4, Format::Q3];

    #[test]
    fn layout_matches_known_codes_and_tight_tail_lengths() {
        assert_eq!(Format::default(), Format::F32);
        assert_eq!(Format::F32.row_bytes(35).unwrap(), 140);
        assert_eq!(Format::Q8.row_bytes(35).unwrap(), 43);
        assert_eq!(Format::Q4.row_bytes(35).unwrap(), 34);
        assert_eq!(Format::Q3.row_bytes(35).unwrap(), 30);
        for format in [
            Format::F32, Format::Q8, Format::Q4, Format::Q3,
            Format::PagedF32, Format::PagedQ8, Format::PagedQ4, Format::PagedQ3,
        ] {
            assert!(format.row_bytes(0).is_err());
            assert!(format.row_bytes(usize::MAX).is_err());
            let name = format.name();
            assert_eq!(serde_json::to_value(format).unwrap(), name);
            assert_eq!(Format::from_str(name, false).unwrap(), format);
        }
        let mut cache = Cache::new(Format::Q3, 1);
        let data = [100., 101., 102., 103., 104., 105., 106., 107.];
        cache.append(&data, &data).unwrap();
        assert_eq!(&cache.flat()[..4], &1.0f32.to_le_bytes());
        assert_eq!(&cache.flat()[4..8], &100.0f32.to_le_bytes());
        assert_eq!(&cache.flat()[8..11], &[0x88, 0xc6, 0xfa]);
        let mut signed = Cache::new(Format::Q8, 1);
        signed.append(&[-127., 0., 127.], &[0.; 3]).unwrap();
        assert_eq!(&signed.flat()[4..7], &[129, 0, 127]);
    }

    #[test]
    fn every_tail_width_stays_inside_half_step_and_constant_blocks_survive() {
        for format in PACKED {
            for width in 1..=97 {
                let k: Vec<f32> = (0..width).map(|i| {
                    let offset = ((i / 32) as f32 - 1.0) * 25.0;
                    offset + ((i * 17) % 31) as f32 * 0.013
                }).collect();
                let mut cache = Cache::new(format, 1);
                cache.append(&k, &vec![0.; width]).unwrap();
                assert_eq!(cache.flat().len(), 2 * format.row_bytes(width).unwrap());
                let mut actual = vec![f32::NAN; width];
                format.visit(&cache.flat()[..cache.row], 0, width, |j, x| actual[j] = x);
                for (src, dst) in k.chunks(BLOCK).zip(actual.chunks(BLOCK)) {
                    let lo = src.iter().copied().fold(f32::INFINITY, f32::min);
                    let hi = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let max_abs = lo.abs().max(hi.abs());
                    let step = match format {
                        Format::Q8 => max_abs / 127.,
                        Format::Q4 => (hi - lo) / 15.,
                        Format::Q3 => (hi - lo) / 7.,
                        _ => unreachable!(),
                    };
                    for (&x, &y) in src.iter().zip(dst) {
                        assert!((x - y).abs() <= 0.5 * step + 2.0 * f32::EPSILON * max_abs);
                    }
                }
                let mut v = vec![f32::NAN; width];
                format.visit(&cache.flat()[cache.row..], 0, width, |j, x| v[j] = x);
                assert!(v.iter().all(|&x| x == 0.0));
            }
        }
    }

    #[test]
    fn grouped_attention_matches_scalar_on_reconstructed_cross_block_heads() {
        let (heads, kv_heads, dim, tokens) = (6, 3, 35, 5);
        let width = kv_heads * dim;
        let query: Vec<f32> = (0..heads * dim).map(|i| (i as f32 * 0.17).sin()).collect();
        for format in PACKED {
            let mut cache = Cache::new(format, tokens);
            for t in 0..tokens {
                let keys: Vec<f32> = (0..width).map(|i| ((t * width + i) as f32 * 0.15).cos()).collect();
                let values: Vec<f32> = (0..width).map(|i| (i as f32 * 0.1).sin() + t as f32).collect();
                cache.append(&keys, &values).unwrap();
            }
            let (mut k, mut v) = (Vec::new(), Vec::new());
            for pair in cache.flat().chunks_exact(2 * cache.row) {
                format.visit(&pair[..cache.row], 0, width, |_, x| k.push(x));
                format.visit(&pair[cache.row..], 0, width, |_, x| v.push(x));
            }
            let mut reference = vec![0.; query.len()];
            let mut actual = vec![0.; query.len()];
            let mut scratch = Vec::new();
            math::attention(&query, &k, &v, tokens, heads, kv_heads, dim, &mut scratch, &mut reference).unwrap();
            cache.attention(&query, tokens, heads, kv_heads, dim, &mut scratch, &mut actual).unwrap();
            assert_eq!(actual, reference);
            assert_eq!(scratch.len(), tokens);
        }
    }

    #[test]
    fn pages_allocate_on_demand_and_release_whole_suffixes() {
        for format in [Format::PagedF32, Format::PagedQ8, Format::PagedQ4, Format::PagedQ3] {
            let limit = 2 * PAGE_TOKENS + 1;
            let stride = format.row_bytes(35).unwrap() * 2;
            let mut cache = Cache::new(format, limit);
            assert!(cache.history.blocks().is_empty());
            let row: Vec<_> = (0..35).map(|i| i as f32).collect();
            for i in 0..limit {
                cache.append(&row, &row).unwrap();
                assert_eq!(cache.history.blocks().len(), i / PAGE_TOKENS + 1);
            }
            let pages = cache.history.blocks();
            let first = pages[0].as_ptr();
            assert_eq!(pages[2].len(), stride);
            assert!(cache.append(&row, &row).is_err());
            cache.truncate(PAGE_TOKENS);
            assert_eq!(cache.history.blocks().len(), 1);
            assert_eq!(cache.history.blocks()[0].len(), PAGE_TOKENS * stride);
            cache.truncate(PAGE_TOKENS - 1);
            for _ in 0..2 {
                cache.append(&[0.; 35], &[0.; 35]).unwrap();
            }
            assert_eq!(cache.history.blocks()[0].as_ptr(), first);
            let pairs: Vec<_> = cache.history.pairs(stride, cache.tokens).collect();
            assert_eq!(pairs.len(), PAGE_TOKENS + 1);
            assert!(pairs[PAGE_TOKENS - 1..].iter().all(|pair| pair.iter().all(|b| *b == 0)));
            cache.truncate(0);
            assert!(cache.history.blocks().is_empty());
        }
    }

    #[test]
    fn paged_forks_share_only_full_pages_and_rewind_privately() {
        for format in [Format::PagedF32, Format::PagedQ8, Format::PagedQ4, Format::PagedQ3] {
            let limit = PAGE_TOKENS * 2 + 1;
            let mut donor = Cache::new(format, limit);
            for i in 0..limit {
                donor.append(&[i as f32], &[7.]).unwrap();
            }
            let mut fork = Cache::new(format, limit);
            assert!(fork.fork_pages(&donor, PAGE_TOKENS + 1).is_err());
            fork.fork_pages(&donor, 2 * PAGE_TOKENS).unwrap();
            assert_eq!(fork.history.blocks().len(), 2);
            for (a, b) in fork.history.blocks().iter().zip(donor.history.blocks()) {
                assert!(Arc::ptr_eq(a, b));
            }
            let stride = fork.row * 2;
            fork.truncate(2 * PAGE_TOKENS - 1);
            assert_eq!(fork.history.pairs(stride, fork.tokens).count(), 2 * PAGE_TOKENS - 1);
            fork.append(&[0.], &[0.]).unwrap();
            assert!(Arc::ptr_eq(&fork.history.blocks()[0], &donor.history.blocks()[0]));
            assert!(!Arc::ptr_eq(&fork.history.blocks()[1], &donor.history.blocks()[1]));
            assert!(fork.history.pairs(stride, fork.tokens).last().unwrap().iter().all(|b| *b == 0));
            assert!(donor.history.pairs(stride, donor.tokens).nth(2 * PAGE_TOKENS - 1)
                .unwrap().iter().any(|b| *b != 0));
            // A shared, logically shortened page can become exclusive before append.
            donor.truncate(PAGE_TOKENS - 1);
            fork.truncate(0);
            donor.append(&[0.], &[0.]).unwrap();
            assert_eq!(donor.history.blocks()[0].len(), stride * PAGE_TOKENS);
            assert!(donor.history.pairs(stride, donor.tokens).last().unwrap().iter().all(|b| *b == 0));
        }
    }

    #[test]
    fn failed_pack_does_not_publish_a_partial_token_or_new_page() {
        let mut cache = Cache::new(Format::PagedQ8, PAGE_TOKENS + 1);
        let stride = Format::PagedQ8.row_bytes(1).unwrap() * 2;
        for i in 0..=PAGE_TOKENS {
            // Q8 rounds the scale for MAX upward, and 127 * scale overflows
            // during reconstruction. Failure occurs after writing the key.
            assert!(cache.append(&[1.], &[f32::MAX]).is_err());
            assert_eq!(cache.tokens, i);
            assert_eq!(cache.history.blocks().len(), i.div_ceil(PAGE_TOKENS));
            assert_eq!(cache.history.pairs(stride, usize::MAX).count(), i);
            cache.append(&[2.], &[3.]).unwrap();
        }
    }

    #[test]
    fn failed_appends_are_atomic_and_rewind_drops_stale_codes() {
        for format in PACKED {
            let mut cache = Cache::new(format, 2);
            cache.append(&[0.; 3], &[0.; 3]).unwrap();
            let first = cache.flat().to_vec();
            assert!(cache.append(&[1.; 2], &[1.; 2]).is_err());
            assert!(cache.append(&[1.; 3], &[1.; 2]).is_err());
            assert!(cache.append(&[f32::NAN; 3], &[1.; 3]).is_err());
            assert!(cache.append(&[1.; 3], &[f32::INFINITY; 3]).is_err());
            assert_eq!(cache.flat(), first.as_slice());
            cache.append(&[1., 2., 3.], &[5., 6., 7.]).unwrap();
            cache.truncate(1);
            assert_eq!(cache.flat(), first.as_slice());
            cache.append(&[0.; 3], &[0.; 3]).unwrap();
            assert_eq!(&cache.flat()[first.len()..], &first[..]);
            let mut out = [0.; 3];
            let mut scores = Vec::new();
            assert!(cache.attention(&[0.; 3], 1, 1, 1, 3, &mut scores, &mut out).is_err());
            assert!(cache.attention(&[0.; 3], 2, 1, 0, 3, &mut scores, &mut out).is_err());
            assert!(cache.attention(&[0.; 3], 2, usize::MAX, 1, 3, &mut scores, &mut out).is_err());
            assert!(cache.attention(&[f32::NAN; 3], 2, 1, 1, 3, &mut scores, &mut out).is_err());
            cache.truncate(0);
            assert!(cache.flat().is_empty());
        }
    }
}
