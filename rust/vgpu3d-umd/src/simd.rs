//! `vgpu_wc_copy.h` parity — copy out of host-visible GPU memory and the
//! RGBA→BGRA pixel swizzle used by the framebuffer/blt readback paths.
//!
//! Layout matches the C header byte for byte:
//!   * SSE4.1 `MOVNTDQA` path for write-combined device memory, selected at
//!     runtime only when the environment says Venus mapped the device memory
//!     write-combined (`VGPU_HOST_MEMORY=write-combined`).
//!   * AVX2 256-bit bulk copy for cached host-visible staging memory
//!     (4 KiB..16 MiB, threshold applied to the *total* bytes of a row block,
//!     resolved once before the row loop).
//!   * AVX2 256-bit `vpshufb` swizzle, falling back to SSSE3 `pshufb`, then a
//!     scalar tail.
//!   * Fused one-pass `MOVNTDQA + PSHUFB` copy-and-swizzle for write-combined
//!     sources (avoiding the second DRAM pass of copy-then-in-place-swizzle).
//!   * Optional non-temporal `_mm256_stream_si256` stores behind the
//!     `BltNtStore` / `VGPU_BLT_NT_STORE` kill switch for large transfers
//!     (>= 1 MiB), with a single `_mm_sfence()` at the end of the call.
//!
//! The public API is safe-slice based (`&[u8]` / `&mut [u8]` with explicit
//! per-row strides); only the `#[target_feature]` kernels contain pointer
//! arithmetic, and they are called after runtime feature detection.

use core::sync::atomic::{AtomicU8, Ordering};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::sync::OnceLock;

const HOST_MEMORY_UNKNOWN: u8 = 0;
const HOST_MEMORY_CACHED: u8 = 1;
const HOST_MEMORY_UNCACHED: u8 = 2;

/// Smallest and largest total byte counts for the AVX2 bulk kernels.
const AVX2_MIN_BYTES: usize = 4096;
const AVX2_MAX_BYTES: usize = 16 << 20;
/// Non-temporal stores are only used for transfers of at least 1 MiB.
const NT_MIN_BYTES: usize = 1 << 20;

/// Copy kernel selected once per call/row block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CopyKernel {
    /// Streaming (MOVNTDQA) loads from write-combined GPU memory.
    Sse41Wc,
    /// AVX2 cached load/store copy.
    Avx2,
    /// AVX2 copy with non-temporal stores to the destination.
    Avx2Nt,
    /// Plain slice copy.
    Slice,
}

/// Swizzle kernel selected once per call/row block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SwizzleKernel {
    Avx2,
    Avx2Nt,
    Ssse3,
    Scalar,
}

/// Fused copy+swizzle kernel selected once per row block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FusedKernel {
    Avx2Wc,
    Sse41Wc,
    /// Fallback: copy rows then swizzle rows in place.
    TwoPass,
}

/// Latch of Venus' `VGPU_HOST_MEMORY` value (UNKNOWN / CACHED / UNCACHED).
/// Venus publishes the variable after creating its first device, so an unset
/// value must not be latched as "cached": only an observed value is cached.
static HOST_MEMORY: AtomicU8 = AtomicU8::new(HOST_MEMORY_UNKNOWN);

fn host_memory_state(state: u8) -> Option<bool> {
    match state {
        HOST_MEMORY_UNCACHED => Some(true),
        HOST_MEMORY_CACHED => Some(false),
        _ => None,
    }
}

fn host_memory_observation(value: &[u8]) -> (u8, bool) {
    let uncached = value == b"write-combined";
    let state = if uncached {
        HOST_MEMORY_UNCACHED
    } else {
        HOST_MEMORY_CACHED
    };
    (state, uncached)
}

/// Does this process map host device memory write-combined?
/// Venus publishes this after creating its first device; an unset variable
/// stays UNKNOWN (rechecked on the next call) rather than latching false.
pub fn gpu_memory_uncached() -> bool {
    if let Some(uncached) = host_memory_state(HOST_MEMORY.load(Ordering::Acquire)) {
        return uncached;
    }
    match crate::os::getenv_a::<64>(c"VGPU_HOST_MEMORY") {
        Some(value) => {
            let (state, uncached) = host_memory_observation(value.as_bytes());
            HOST_MEMORY.store(state, Ordering::Release);
            uncached
        }
        None => false,
    }
}

fn have_sse41() -> bool {
    static HAVE: OnceLock<bool> = OnceLock::new();
    *HAVE.get_or_init(|| is_x86_feature_detected!("sse4.1"))
}

fn have_ssse3() -> bool {
    static HAVE: OnceLock<bool> = OnceLock::new();
    *HAVE.get_or_init(|| is_x86_feature_detected!("ssse3"))
}

fn have_avx2() -> bool {
    static HAVE: OnceLock<bool> = OnceLock::new();
    *HAVE.get_or_init(|| is_x86_feature_detected!("avx2"))
}

/// `HKLM\SOFTWARE\vgpu BltAvx2` (REG_DWORD) = 0 turns the AVX2 staging copy
/// off; default on. Read once per process through `crate::config`.
fn avx2_copy_enabled() -> bool {
    crate::config::config().blt_avx2
}

/// `HKLM\SOFTWARE\vgpu BltNtStore` / `VGPU_BLT_NT_STORE` enables non-temporal
/// destination stores for large blt copies/swizzles. Default off.
fn nt_store_enabled() -> bool {
    crate::config::config().blt_nt_store
}

/// Pure kernel selection for a copy of `len` bytes (total bytes across the
/// row block, not a single row), so it can be unit tested without touching
/// the process environment.
fn resolve_copy_kernel(
    len: usize,
    sse41: bool,
    uncached: bool,
    avx2_enabled: bool,
    avx2: bool,
    nt_store: bool,
) -> CopyKernel {
    if sse41 && uncached {
        CopyKernel::Sse41Wc
    } else if avx2_enabled && avx2 && (AVX2_MIN_BYTES..=AVX2_MAX_BYTES).contains(&len) {
        if nt_store && len >= NT_MIN_BYTES {
            CopyKernel::Avx2Nt
        } else {
            CopyKernel::Avx2
        }
    } else {
        CopyKernel::Slice
    }
}

/// Pure kernel selection for an RGBA→BGRA swizzle of `len` bytes.
fn resolve_swizzle_kernel(
    len: usize,
    avx2: bool,
    ssse3: bool,
    nt_store: bool,
) -> SwizzleKernel {
    if avx2 {
        if nt_store && len >= NT_MIN_BYTES {
            SwizzleKernel::Avx2Nt
        } else {
            SwizzleKernel::Avx2
        }
    } else if ssse3 {
        SwizzleKernel::Ssse3
    } else {
        SwizzleKernel::Scalar
    }
}

/// Pure kernel selection for the fused copy+swizzle path.
fn resolve_fused_kernel(
    len: usize,
    avx2: bool,
    sse41: bool,
    uncached: bool,
) -> FusedKernel {
    if uncached && avx2 && len > 0 {
        FusedKernel::Avx2Wc
    } else if uncached && sse41 && len > 0 {
        FusedKernel::Sse41Wc
    } else {
        FusedKernel::TwoPass
    }
}

/// Orders the non-temporal stores emitted by the `*_nt` kernels before any
/// later memory operation. Issued once per public row-block call.
fn nt_fence() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_sfence` has no memory operands and is available on every
    // x86_64 CPU; it only orders prior non-temporal stores.
    unsafe {
        _mm_sfence();
    }
}

/// True when `buf_len` can hold `rows` rows of `row_bytes` bytes laid out at
/// `stride` bytes per row (checked arithmetic, never panics).
pub fn rows_fit(buf_len: usize, row_bytes: usize, stride: usize, rows: usize) -> bool {
    if rows == 0 {
        return true;
    }
    let Some(last) = rows.checked_sub(1) else {
        return false;
    };
    let Some(span) = last
        .checked_mul(stride)
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return false;
    };
    span <= buf_len
}

/// Plain slice copy for equal/min lengths without panicking on mismatches.
fn copy_slice_plain(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    if let (Some(d), Some(s)) = (dst.get_mut(..n), src.get(..n)) {
        d.copy_from_slice(s);
    }
}

/// `copy_avx2`: 64-byte-per-iteration unaligned AVX2 copy over equal-length
/// slices, memcpy tail.
#[target_feature(enable = "avx2")]
unsafe fn copy_avx2(dst: &mut [u8], src: &[u8]) {
    let mut n = dst.len().min(src.len());
    let mut d = dst.as_mut_ptr();
    let mut s = src.as_ptr();
    // SAFETY: dst/src are valid slices of at least `n` bytes and do not
    // overlap (caller contract for the copy APIs); the AVX2 feature is
    // detected before calling this kernel.
    unsafe {
        while n >= 64 {
            let a = _mm256_loadu_si256(s as *const __m256i);
            let b = _mm256_loadu_si256(s.add(32) as *const __m256i);
            _mm256_storeu_si256(d as *mut __m256i, a);
            _mm256_storeu_si256(d.add(32) as *mut __m256i, b);
            d = d.add(64);
            s = s.add(64);
            n -= 64;
        }
        while n >= 32 {
            let a = _mm256_loadu_si256(s as *const __m256i);
            _mm256_storeu_si256(d as *mut __m256i, a);
            d = d.add(32);
            s = s.add(32);
            n -= 32;
        }
        if n != 0 {
            std::ptr::copy_nonoverlapping(s, d, n);
        }
    }
}

/// `copy_avx2_nt`: AVX2 copy with non-temporal stores. The destination is
/// peeled to 32-byte alignment; the head and tail use ordinary stores.
/// The caller emits one `_mm_sfence()` after the whole row block.
#[target_feature(enable = "avx2")]
unsafe fn copy_avx2_nt(dst: &mut [u8], src: &[u8]) {
    let mut n = dst.len().min(src.len());
    let mut d = dst.as_mut_ptr();
    let mut s = src.as_ptr();
    // SAFETY: dst/src are valid slices of at least `n` bytes and do not
    // overlap; temporary store into `d` requires it aligned to 32 bytes,
    // which the head peel provides; AVX2 is detected before the call.
    unsafe {
        let head = (32 - ((d as usize) & 31)) & 31;
        if head != 0 {
            let k = head.min(n);
            std::ptr::copy_nonoverlapping(s, d, k);
            d = d.add(k);
            s = s.add(k);
            n -= k;
        }
        while n >= 64 {
            let a = _mm256_loadu_si256(s as *const __m256i);
            let b = _mm256_loadu_si256(s.add(32) as *const __m256i);
            _mm256_stream_si256(d as *mut __m256i, a);
            _mm256_stream_si256(d.add(32) as *mut __m256i, b);
            d = d.add(64);
            s = s.add(64);
            n -= 64;
        }
        while n >= 32 {
            let a = _mm256_loadu_si256(s as *const __m256i);
            _mm256_stream_si256(d as *mut __m256i, a);
            d = d.add(32);
            s = s.add(32);
            n -= 32;
        }
        if n != 0 {
            std::ptr::copy_nonoverlapping(s, d, n);
        }
    }
}

/// `vgpu_copy_from_gpu_sse41`: align the source, then stream-load 64 bytes per
/// iteration (16-byte tail), plain memcpy for the unaligned head and tail.
#[target_feature(enable = "sse4.1")]
unsafe fn copy_from_gpu_sse41(dst: &mut [u8], src: &[u8]) {
    let mut n = dst.len().min(src.len());
    let mut d = dst.as_mut_ptr();
    let mut s = src.as_ptr();
    // SAFETY: dst/src are valid slices of at least `n` bytes and do not
    // overlap; streaming loads only run on 16-byte aligned source addresses.
    unsafe {
        let head = (16 - ((s as usize) & 15)) & 15;
        if head != 0 {
            let k = head.min(n);
            std::ptr::copy_nonoverlapping(s, d, k);
            d = d.add(k);
            s = s.add(k);
            n -= k;
        }
        while n >= 64 {
            let a = _mm_stream_load_si128(s as *const __m128i);
            let b = _mm_stream_load_si128(s.add(16) as *const __m128i);
            let c = _mm_stream_load_si128(s.add(32) as *const __m128i);
            let e = _mm_stream_load_si128(s.add(48) as *const __m128i);
            _mm_storeu_si128(d as *mut __m128i, a);
            _mm_storeu_si128(d.add(16) as *mut __m128i, b);
            _mm_storeu_si128(d.add(32) as *mut __m128i, c);
            _mm_storeu_si128(d.add(48) as *mut __m128i, e);
            d = d.add(64);
            s = s.add(64);
            n -= 64;
        }
        while n >= 16 {
            let v = _mm_stream_load_si128(s as *const __m128i);
            _mm_storeu_si128(d as *mut __m128i, v);
            d = d.add(16);
            s = s.add(16);
            n -= 16;
        }
        if n != 0 {
            std::ptr::copy_nonoverlapping(s, d, n);
        }
    }
}

/// Runs the copy kernel already resolved for the current transfer.
/// `# Safety`-style contract: `kernel` must have been chosen by
/// `resolve_copy_kernel` for a CPU whose features were actually detected.
unsafe fn run_copy_kernel(kernel: CopyKernel, dst: &mut [u8], src: &[u8]) {
    // SAFETY: the resolver only returns Sse41Wc/Avx2/Avx2Nt when the matching
    // runtime feature check succeeded for this CPU; slices are valid for the
    // requested copy lengths.
    unsafe {
        match kernel {
            CopyKernel::Sse41Wc => copy_from_gpu_sse41(dst, src),
            CopyKernel::Avx2 => copy_avx2(dst, src),
            CopyKernel::Avx2Nt => copy_avx2_nt(dst, src),
            CopyKernel::Slice => copy_slice_plain(dst, src),
        }
    }
}

/// Copies `src` into `dst` (`dst` at least as long as `src`). Streams from
/// write-combined GPU memory when Venus reports it, uses AVX2 for cached
/// staging sizes (4 KiB..16 MiB), and falls back to the standard copy
/// otherwise.
pub fn copy_from_gpu(dst: &mut [u8], src: &[u8]) -> bool {
    let Some(d) = dst.get_mut(..src.len()) else {
        return false;
    };
    let len = src.len();
    if len == 0 {
        return true;
    }
    let kernel = resolve_copy_kernel(
        len,
        have_sse41(),
        gpu_memory_uncached(),
        avx2_copy_enabled(),
        have_avx2(),
        nt_store_enabled(),
    );
    // SAFETY: resolver checked the matching CPU feature for `kernel`; both
    // slices have `len` bytes.
    unsafe { run_copy_kernel(kernel, d, src) };
    if kernel == CopyKernel::Avx2Nt {
        nt_fence();
    }
    true
}

/// Copies `rows` rows of `row_bytes` from `src` (row stride `src_stride`) to
/// `dst` (row stride `dst_stride`). Returns false if the strides/buffer sizes
/// do not fit the requested rectangle. The copy kernel and all feature/config
/// checks are resolved once before the row loop; the AVX2 size threshold uses
/// the total bytes (`rows * row_bytes`), so narrow (< 1024 px) windows still
/// take the AVX2 kernel.
pub fn copy_rows(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    row_bytes: usize,
    rows: usize,
) -> bool {
    if rows == 0 || row_bytes == 0 {
        return true;
    }
    if row_bytes > dst_stride || row_bytes > src_stride {
        return false;
    }
    if !rows_fit(dst.len(), row_bytes, dst_stride, rows)
        || !rows_fit(src.len(), row_bytes, src_stride, rows)
    {
        return false;
    }
    let Some(total) = rows.checked_mul(row_bytes) else {
        return false;
    };
    let kernel = resolve_copy_kernel(
        total,
        have_sse41(),
        gpu_memory_uncached(),
        avx2_copy_enabled(),
        have_avx2(),
        nt_store_enabled(),
    );
    if dst_stride == row_bytes && src_stride == row_bytes {
        let Some(d) = dst.get_mut(..total) else {
            return false;
        };
        let Some(s) = src.get(..total) else {
            return false;
        };
        // SAFETY: resolver checked the matching CPU feature for `kernel`;
        // both slices hold `total` bytes.
        unsafe { run_copy_kernel(kernel, d, s) };
    } else {
        for y in 0..rows {
            let Some(d_off) = y.checked_mul(dst_stride) else {
                return false;
            };
            let Some(s_off) = y.checked_mul(src_stride) else {
                return false;
            };
            let Some(d_end) = d_off.checked_add(row_bytes) else {
                return false;
            };
            let Some(s_end) = s_off.checked_add(row_bytes) else {
                return false;
            };
            let Some(d) = dst.get_mut(d_off..d_end) else {
                return false;
            };
            let Some(s) = src.get(s_off..s_end) else {
                return false;
            };
            // SAFETY: resolver checked the matching CPU feature for `kernel`;
            // the row slices hold `row_bytes` bytes each.
            unsafe { run_copy_kernel(kernel, d, s) };
        }
    }
    if kernel == CopyKernel::Avx2Nt {
        nt_fence();
    }
    true
}

fn swizzle_pixel(p: u32) -> u32 {
    (p & 0xff00_ff00u32) | ((p & 0xffu32) << 16) | ((p >> 16) & 0xffu32)
}

/// Reads one little/native-endian 32-bit pixel at byte offset `off` without
/// alignment assumptions; `None` when out of bounds.
pub fn read_pixel(buf: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let bytes = buf.get(off..end)?;
    let arr: [u8; 4] = bytes.try_into().ok()?;
    Some(u32::from_ne_bytes(arr))
}

/// Scalar RGBA→BGRA swizzle of `dst.len().min(src.len()) / 4` pixels using
/// safe byte reads/writes, so odd row alignments are fine.
fn swizzle_row_scalar(dst: &mut [u8], src: &[u8]) {
    let pixels = dst.len().min(src.len()) / 4;
    for i in 0..pixels {
        let off = i * 4;
        let Some(p) = read_pixel(src, off) else {
            return;
        };
        let s = swizzle_pixel(p).to_ne_bytes();
        let Some(d) = dst.get_mut(off..off + 4) else {
            return;
        };
        d.copy_from_slice(&s);
    }
}

fn swizzle_row_scalar_in_place(buf: &mut [u8]) {
    let pixels = buf.len() / 4;
    for i in 0..pixels {
        let off = i * 4;
        let Some(p) = read_pixel(buf, off) else {
            return;
        };
        let s = swizzle_pixel(p).to_ne_bytes();
        let Some(d) = buf.get_mut(off..off + 4) else {
            return;
        };
        d.copy_from_slice(&s);
    }
}

/// `vgpu_swizzle_rgba_bgra_ssse3`: 4 pixels per iteration with `pshufb`.
#[target_feature(enable = "ssse3")]
unsafe fn swizzle_row_ssse3(dst: &mut [u8], src: &[u8]) {
    let pixels = dst.len().min(src.len()) / 4;
    let d = dst.as_mut_ptr() as *mut u32;
    let s = src.as_ptr() as *const u32;
    let mut i = 0;
    // SAFETY: dst/src slices hold at least `pixels * 4` bytes; unaligned
    // loads/stores stay inside that range, and SSSE3 is detected before the
    // call. `i` advances by 4 pixels inside the packed 128-bit load/store.
    unsafe {
        let mask = _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
        while i + 4 <= pixels {
            let v = _mm_loadu_si128(s.add(i) as *const __m128i);
            _mm_storeu_si128(d.add(i) as *mut __m128i, _mm_shuffle_epi8(v, mask));
            i += 4;
        }
        while i < pixels {
            let p = core::ptr::read_unaligned(s.add(i));
            core::ptr::write_unaligned(d.add(i), swizzle_pixel(p));
            i += 1;
        }
    }
}

/// In-place variant used after the two-pass streaming copy.
#[target_feature(enable = "ssse3")]
unsafe fn swizzle_row_ssse3_in_place(buf: &mut [u8]) {
    let pixels = buf.len() / 4;
    let p = buf.as_mut_ptr() as *mut u32;
    let mut i = 0;
    // SAFETY: buf holds at least `pixels * 4` bytes; loads and stores access
    // the same in-bounds pixels (in-place swizzle), SSSE3 detected by caller.
    unsafe {
        let mask = _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
        while i + 4 <= pixels {
            let v = _mm_loadu_si128(p.add(i) as *const __m128i);
            _mm_storeu_si128(p.add(i) as *mut __m128i, _mm_shuffle_epi8(v, mask));
            i += 4;
        }
        while i < pixels {
            let v = core::ptr::read_unaligned(p.add(i));
            core::ptr::write_unaligned(p.add(i), swizzle_pixel(v));
            i += 1;
        }
    }
}

/// 256-bit AVX2 RGBA→BGRA swizzle: 16 pixels (64 bytes, one cache line) per
/// loop iteration (2x unrolled 32-byte shuffles), then an 8-pixel vector and a
/// 4-pixel 128-bit/1-pixel scalar tail.
#[target_feature(enable = "avx2")]
unsafe fn swizzle_row_avx2(dst: &mut [u8], src: &[u8]) {
    let pixels = dst.len().min(src.len()) / 4;
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let mut i = 0usize;
    // SAFETY: dst/src slices hold at least `pixels * 4` bytes; all unaligned
    // loads/stores stay inside both slices and AVX2 was detected by the caller.
    unsafe {
        let mask = _mm256_setr_epi8(
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
        );
        while i + 16 <= pixels {
            let off = i * 4;
            let v0 = _mm256_loadu_si256(s.add(off) as *const __m256i);
            let v1 = _mm256_loadu_si256(s.add(off + 32) as *const __m256i);
            _mm256_storeu_si256(d.add(off) as *mut __m256i, _mm256_shuffle_epi8(v0, mask));
            _mm256_storeu_si256(
                d.add(off + 32) as *mut __m256i,
                _mm256_shuffle_epi8(v1, mask),
            );
            i += 16;
        }
        while i + 8 <= pixels {
            let off = i * 4;
            let v = _mm256_loadu_si256(s.add(off) as *const __m256i);
            _mm256_storeu_si256(d.add(off) as *mut __m256i, _mm256_shuffle_epi8(v, mask));
            i += 8;
        }
        if i + 4 <= pixels {
            let off = i * 4;
            let m128 = _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
            let v = _mm_loadu_si128(s.add(off) as *const __m128i);
            _mm_storeu_si128(d.add(off) as *mut __m128i, _mm_shuffle_epi8(v, m128));
            i += 4;
        }
        while i < pixels {
            let off = i * 4;
            let p = core::ptr::read_unaligned(s.add(off) as *const u32);
            core::ptr::write_unaligned(d.add(off) as *mut u32, swizzle_pixel(p));
            i += 1;
        }
    }
}

/// 256-bit AVX2 in-place swizzle.
#[target_feature(enable = "avx2")]
unsafe fn swizzle_row_avx2_in_place(buf: &mut [u8]) {
    let pixels = buf.len() / 4;
    let p = buf.as_mut_ptr();
    let mut i = 0usize;
    // SAFETY: buf holds at least `pixels * 4` bytes; loads and stores access
    // the same in-bounds pixels (in-place), AVX2 detected by the caller.
    unsafe {
        let mask = _mm256_setr_epi8(
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
        );
        while i + 16 <= pixels {
            let off = i * 4;
            let v0 = _mm256_loadu_si256(p.add(off) as *const __m256i);
            let v1 = _mm256_loadu_si256(p.add(off + 32) as *const __m256i);
            _mm256_storeu_si256(p.add(off) as *mut __m256i, _mm256_shuffle_epi8(v0, mask));
            _mm256_storeu_si256(
                p.add(off + 32) as *mut __m256i,
                _mm256_shuffle_epi8(v1, mask),
            );
            i += 16;
        }
        while i + 8 <= pixels {
            let off = i * 4;
            let v = _mm256_loadu_si256(p.add(off) as *const __m256i);
            _mm256_storeu_si256(p.add(off) as *mut __m256i, _mm256_shuffle_epi8(v, mask));
            i += 8;
        }
        if i + 4 <= pixels {
            let off = i * 4;
            let m128 = _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
            let v = _mm_loadu_si128(p.add(off) as *const __m128i);
            _mm_storeu_si128(p.add(off) as *mut __m128i, _mm_shuffle_epi8(v, m128));
            i += 4;
        }
        while i < pixels {
            let off = i * 4;
            let v = core::ptr::read_unaligned(p.add(off) as *const u32);
            core::ptr::write_unaligned(p.add(off) as *mut u32, swizzle_pixel(v));
            i += 1;
        }
    }
}

/// AVX2 swizzle with non-temporal stores. The destination start is peeled to
/// 32-byte alignment with scalar swizzled pixels, then 64-byte iterations use
/// `_mm256_stream_si256`; the sub-8-pixel tail uses ordinary stores. The
/// caller emits one `_mm_sfence()` after the whole row block.
#[target_feature(enable = "avx2")]
unsafe fn swizzle_row_avx2_nt(dst: &mut [u8], src: &[u8]) {
    let pixels = dst.len().min(src.len()) / 4;
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    if ((d as usize) & 3) != 0 {
        // SAFETY: dst/src hold `pixels` pixels; dst is not pixel-aligned so
        // it cannot be peeled to a 32-byte boundary - use the unaligned
        // AVX2 store kernel, AVX2 detected by the caller.
        unsafe { swizzle_row_avx2(dst, src) };
        return;
    }
    let mut i = 0usize;
    // SAFETY: dst/src slices hold at least `pixels * 4` bytes; the head peel
    // aligns `d` to 32 bytes before every streaming store and all accesses
    // stay in bounds; AVX2 detected by the caller.
    unsafe {
        let mask = _mm256_setr_epi8(
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
        );
        let head_bytes = (32 - ((d as usize) & 31)) & 31;
        let head_pixels = (head_bytes / 4).min(pixels);
        while i < head_pixels {
            let off = i * 4;
            let p = core::ptr::read_unaligned(s.add(off) as *const u32);
            core::ptr::write_unaligned(d.add(off) as *mut u32, swizzle_pixel(p));
            i += 1;
        }
        while i + 16 <= pixels {
            let off = i * 4;
            let v0 = _mm256_loadu_si256(s.add(off) as *const __m256i);
            let v1 = _mm256_loadu_si256(s.add(off + 32) as *const __m256i);
            _mm256_stream_si256(d.add(off) as *mut __m256i, _mm256_shuffle_epi8(v0, mask));
            _mm256_stream_si256(
                d.add(off + 32) as *mut __m256i,
                _mm256_shuffle_epi8(v1, mask),
            );
            i += 16;
        }
        while i + 8 <= pixels {
            let off = i * 4;
            let v = _mm256_loadu_si256(s.add(off) as *const __m256i);
            _mm256_stream_si256(d.add(off) as *mut __m256i, _mm256_shuffle_epi8(v, mask));
            i += 8;
        }
        while i < pixels {
            let off = i * 4;
            let p = core::ptr::read_unaligned(s.add(off) as *const u32);
            core::ptr::write_unaligned(d.add(off) as *mut u32, swizzle_pixel(p));
            i += 1;
        }
    }
}

/// Fused one-pass copy+swizzle from write-combined memory using AVX2
/// `_mm256_stream_load_si256` + `_mm256_shuffle_epi8`. The source is peeled to
/// 32-byte alignment at a pixel boundary (requires the source start to be
/// 4-byte aligned; otherwise falls back to unaligned AVX2 load/shuffle).
#[target_feature(enable = "avx2")]
unsafe fn copy_swizzle_row_avx2_wc(dst: &mut [u8], src: &[u8]) {
    let pixels = dst.len().min(src.len()) / 4;
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    if ((s as usize) & 3) != 0 {
        // SAFETY: dst/src hold `pixels` pixels; falls back to the unaligned
        // AVX2 swizzle kernel, AVX2 detected by the caller.
        unsafe { swizzle_row_avx2(dst, src) };
        return;
    }
    let mut i = 0usize;
    // SAFETY: dst/src slices hold at least `pixels * 4` bytes; the head peel
    // aligns `s` to 32 bytes before every streaming load, subsequent 8/4-pixel
    // steps preserve 32/16-byte alignment, and all accesses stay in bounds;
    // AVX2 detected by the caller.
    unsafe {
        let mask = _mm256_setr_epi8(
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
        );
        let head_bytes = (32 - ((s as usize) & 31)) & 31;
        let head_pixels = (head_bytes / 4).min(pixels);
        while i < head_pixels {
            let off = i * 4;
            let p = core::ptr::read_unaligned(s.add(off) as *const u32);
            core::ptr::write_unaligned(d.add(off) as *mut u32, swizzle_pixel(p));
            i += 1;
        }
        while i + 16 <= pixels {
            let off = i * 4;
            let v0 = _mm256_stream_load_si256(s.add(off) as *const __m256i);
            let v1 = _mm256_stream_load_si256(s.add(off + 32) as *const __m256i);
            _mm256_storeu_si256(d.add(off) as *mut __m256i, _mm256_shuffle_epi8(v0, mask));
            _mm256_storeu_si256(
                d.add(off + 32) as *mut __m256i,
                _mm256_shuffle_epi8(v1, mask),
            );
            i += 16;
        }
        while i + 8 <= pixels {
            let off = i * 4;
            let v = _mm256_stream_load_si256(s.add(off) as *const __m256i);
            _mm256_storeu_si256(d.add(off) as *mut __m256i, _mm256_shuffle_epi8(v, mask));
            i += 8;
        }
        if i + 4 <= pixels {
            let off = i * 4;
            let m128 = _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
            let v = _mm_stream_load_si128(s.add(off) as *const __m128i);
            _mm_storeu_si128(d.add(off) as *mut __m128i, _mm_shuffle_epi8(v, m128));
            i += 4;
        }
        while i < pixels {
            let off = i * 4;
            let p = core::ptr::read_unaligned(s.add(off) as *const u32);
            core::ptr::write_unaligned(d.add(off) as *mut u32, swizzle_pixel(p));
            i += 1;
        }
    }
}

/// Fused one-pass copy+swizzle from write-combined memory using SSE4.1
/// `_mm_stream_load_si128` + `_mm_shuffle_epi8` (2x unrolled = 32 bytes per
/// iteration).
#[target_feature(enable = "sse4.1")]
unsafe fn copy_swizzle_row_sse41_wc(dst: &mut [u8], src: &[u8]) {
    let pixels = dst.len().min(src.len()) / 4;
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    if ((s as usize) & 3) != 0 {
        swizzle_row_scalar(dst, src);
        return;
    }
    let mut i = 0usize;
    // SAFETY: dst/src slices hold at least `pixels * 4` bytes; the head peel
    // aligns `s` to 16 bytes before every streaming load and all accesses stay
    // in bounds; SSE4.1 detected by the caller.
    unsafe {
        let mask = _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
        let head_bytes = (16 - ((s as usize) & 15)) & 15;
        let head_pixels = (head_bytes / 4).min(pixels);
        while i < head_pixels {
            let off = i * 4;
            let p = core::ptr::read_unaligned(s.add(off) as *const u32);
            core::ptr::write_unaligned(d.add(off) as *mut u32, swizzle_pixel(p));
            i += 1;
        }
        while i + 8 <= pixels {
            let off = i * 4;
            let v0 = _mm_stream_load_si128(s.add(off) as *const __m128i);
            let v1 = _mm_stream_load_si128(s.add(off + 16) as *const __m128i);
            _mm_storeu_si128(d.add(off) as *mut __m128i, _mm_shuffle_epi8(v0, mask));
            _mm_storeu_si128(d.add(off + 16) as *mut __m128i, _mm_shuffle_epi8(v1, mask));
            i += 8;
        }
        if i + 4 <= pixels {
            let off = i * 4;
            let v = _mm_stream_load_si128(s.add(off) as *const __m128i);
            _mm_storeu_si128(d.add(off) as *mut __m128i, _mm_shuffle_epi8(v, mask));
            i += 4;
        }
        while i < pixels {
            let off = i * 4;
            let p = core::ptr::read_unaligned(s.add(off) as *const u32);
            core::ptr::write_unaligned(d.add(off) as *mut u32, swizzle_pixel(p));
            i += 1;
        }
    }
}

fn swizzle_row(dst: &mut [u8], src: &[u8]) {
    if have_avx2() {
        // SAFETY: slices have equal pixel counts and AVX2 was detected.
        unsafe { swizzle_row_avx2(dst, src) };
    } else if have_ssse3() {
        // SAFETY: slices have equal pixel counts and SSSE3 was detected.
        unsafe { swizzle_row_ssse3(dst, src) };
    } else {
        swizzle_row_scalar(dst, src);
    }
}

fn swizzle_row_in_place(buf: &mut [u8]) {
    if have_avx2() {
        // SAFETY: buf length is 4-aligned pixels; AVX2 was detected.
        unsafe { swizzle_row_avx2_in_place(buf) };
    } else if have_ssse3() {
        // SAFETY: buf length is 4-aligned pixels; SSSE3 was detected.
        unsafe { swizzle_row_ssse3_in_place(buf) };
    } else {
        swizzle_row_scalar_in_place(buf);
    }
}

/// Runs the swizzle kernel already resolved for the current transfer.
unsafe fn run_swizzle_kernel(kernel: SwizzleKernel, dst: &mut [u8], src: &[u8]) {
    // SAFETY: the resolver only returns Avx2/Avx2Nt/Ssse3 when the matching
    // runtime feature check succeeded for this CPU; slices hold valid pixels.
    unsafe {
        match kernel {
            SwizzleKernel::Avx2 => swizzle_row_avx2(dst, src),
            SwizzleKernel::Avx2Nt => swizzle_row_avx2_nt(dst, src),
            SwizzleKernel::Ssse3 => swizzle_row_ssse3(dst, src),
            SwizzleKernel::Scalar => swizzle_row_scalar(dst, src),
        }
    }
}

unsafe fn run_swizzle_in_place_kernel(kernel: SwizzleKernel, buf: &mut [u8]) {
    // SAFETY: the resolver only returns Avx2/Ssse3 when the matching runtime
    // feature check succeeded for this CPU; buf holds valid pixels.
    unsafe {
        match kernel {
            SwizzleKernel::Avx2 | SwizzleKernel::Avx2Nt => swizzle_row_avx2_in_place(buf),
            SwizzleKernel::Ssse3 => swizzle_row_ssse3_in_place(buf),
            SwizzleKernel::Scalar => swizzle_row_scalar_in_place(buf),
        }
    }
}

/// RGBA→BGRA swizzle of two equal-length byte slices (length a multiple of
/// 4, not overlapping). Returns false when the geometry is not pixel-aligned.
pub fn swizzle_rgba_bgra(dst: &mut [u8], src: &[u8]) -> bool {
    if dst.len() != src.len() || !dst.len().is_multiple_of(4) {
        return false;
    }
    swizzle_row(dst, src);
    true
}

/// In-place RGBA→BGRA swizzle (`buf.len()` a multiple of 4). Returns false
/// when the length is not pixel-aligned.
pub fn swizzle_rgba_bgra_in_place(buf: &mut [u8]) -> bool {
    if !buf.len().is_multiple_of(4) {
        return false;
    }
    swizzle_row_in_place(buf);
    true
}

/// Swizzles `rows` rows of `row_bytes` (must be a multiple of 4) from `src`
/// at `src_stride` into `dst` at `dst_stride`. Returns false on bad geometry.
/// Contiguous rows (`dst_stride == src_stride == row_bytes`) take a single
/// kernel call over the whole block; the kernel is resolved once before the
/// row loop.
pub fn swizzle_rows(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    row_bytes: usize,
    rows: usize,
) -> bool {
    if rows == 0 || row_bytes == 0 {
        return true;
    }
    if !row_bytes.is_multiple_of(4) || row_bytes > dst_stride || row_bytes > src_stride {
        return false;
    }
    if !rows_fit(dst.len(), row_bytes, dst_stride, rows)
        || !rows_fit(src.len(), row_bytes, src_stride, rows)
    {
        return false;
    }
    let Some(total) = rows.checked_mul(row_bytes) else {
        return false;
    };
    let kernel = resolve_swizzle_kernel(total, have_avx2(), have_ssse3(), nt_store_enabled());
    if dst_stride == row_bytes && src_stride == row_bytes {
        let Some(d) = dst.get_mut(..total) else {
            return false;
        };
        let Some(s) = src.get(..total) else {
            return false;
        };
        // SAFETY: resolver checked the matching CPU feature for `kernel`;
        // both slices hold `total` bytes (whole pixels).
        unsafe { run_swizzle_kernel(kernel, d, s) };
    } else {
        for y in 0..rows {
            let Some(d_off) = y.checked_mul(dst_stride) else {
                return false;
            };
            let Some(s_off) = y.checked_mul(src_stride) else {
                return false;
            };
            let Some(d_end) = d_off.checked_add(row_bytes) else {
                return false;
            };
            let Some(s_end) = s_off.checked_add(row_bytes) else {
                return false;
            };
            let Some(d) = dst.get_mut(d_off..d_end) else {
                return false;
            };
            let Some(s) = src.get(s_off..s_end) else {
                return false;
            };
            // SAFETY: resolver checked the matching CPU feature for `kernel`;
            // row slices hold `row_bytes` bytes.
            unsafe { run_swizzle_kernel(kernel, d, s) };
        }
    }
    if kernel == SwizzleKernel::Avx2Nt {
        nt_fence();
    }
    true
}

/// In-place row swizzle of `buf` with `stride`; `row_bytes` must be a
/// multiple of 4 and at most `stride`. Contiguous rows take a single kernel
/// call over the whole block.
pub fn swizzle_rows_in_place(
    buf: &mut [u8],
    stride: usize,
    row_bytes: usize,
    rows: usize,
) -> bool {
    if rows == 0 || row_bytes == 0 {
        return true;
    }
    if !row_bytes.is_multiple_of(4) || row_bytes > stride {
        return false;
    }
    if !rows_fit(buf.len(), row_bytes, stride, rows) {
        return false;
    }
    let Some(total) = rows.checked_mul(row_bytes) else {
        return false;
    };
    let kernel = resolve_swizzle_kernel(total, have_avx2(), have_ssse3(), false);
    if stride == row_bytes {
        let Some(d) = buf.get_mut(..total) else {
            return false;
        };
        // SAFETY: resolver checked the matching CPU feature for `kernel`;
        // buf holds `total` bytes (whole pixels).
        unsafe { run_swizzle_in_place_kernel(kernel, d) };
    } else {
        for y in 0..rows {
            let Some(off) = y.checked_mul(stride) else {
                return false;
            };
            let Some(end) = off.checked_add(row_bytes) else {
                return false;
            };
            let Some(d) = buf.get_mut(off..end) else {
                return false;
            };
            // SAFETY: resolver checked the matching CPU feature for `kernel`;
            // row slice holds `row_bytes` bytes.
            unsafe { run_swizzle_in_place_kernel(kernel, d) };
        }
    }
    true
}

/// Swizzles `rows` rows RGBA→BGRA while streaming the source, fusing the copy
/// and swizzle in one pass when the source is write-combined and SSE4.1/AVX2
/// is available (otherwise falls back to copy_rows + swizzle_rows_in_place).
/// Used by the blt source path to avoid reading the destination buffer a
/// second time on write-combined hosts.
pub fn copy_swizzle_rows(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    row_bytes: usize,
    rows: usize,
) -> bool {
    if rows == 0 || row_bytes == 0 {
        return true;
    }
    if !row_bytes.is_multiple_of(4) || row_bytes > dst_stride || row_bytes > src_stride {
        return false;
    }
    if !rows_fit(dst.len(), row_bytes, dst_stride, rows)
        || !rows_fit(src.len(), row_bytes, src_stride, rows)
    {
        return false;
    }
    let Some(total) = rows.checked_mul(row_bytes) else {
        return false;
    };
    let kernel = resolve_fused_kernel(total, have_avx2(), have_sse41(), gpu_memory_uncached());
    if kernel == FusedKernel::TwoPass {
        return copy_rows(dst, dst_stride, src, src_stride, row_bytes, rows)
            && swizzle_rows_in_place(dst, dst_stride, row_bytes, rows);
    }
    if dst_stride == row_bytes && src_stride == row_bytes {
        let Some(d) = dst.get_mut(..total) else {
            return false;
        };
        let Some(s) = src.get(..total) else {
            return false;
        };
        // SAFETY: resolver checked the fused kernel's CPU feature; both slices
        // hold `total` bytes (whole pixels).
        unsafe {
            match kernel {
                FusedKernel::Avx2Wc => copy_swizzle_row_avx2_wc(d, s),
                FusedKernel::Sse41Wc => copy_swizzle_row_sse41_wc(d, s),
                FusedKernel::TwoPass => unreachable!(),
            }
        }
    } else {
        for y in 0..rows {
            let Some(d_off) = y.checked_mul(dst_stride) else {
                return false;
            };
            let Some(s_off) = y.checked_mul(src_stride) else {
                return false;
            };
            let Some(d_end) = d_off.checked_add(row_bytes) else {
                return false;
            };
            let Some(s_end) = s_off.checked_add(row_bytes) else {
                return false;
            };
            let Some(d) = dst.get_mut(d_off..d_end) else {
                return false;
            };
            let Some(s) = src.get(s_off..s_end) else {
                return false;
            };
            // SAFETY: resolver checked the fused kernel's CPU feature; row
            // slices hold `row_bytes` bytes (whole pixels).
            unsafe {
                match kernel {
                    FusedKernel::Avx2Wc => copy_swizzle_row_avx2_wc(d, s),
                    FusedKernel::Sse41Wc => copy_swizzle_row_sse41_wc(d, s),
                    FusedKernel::TwoPass => unreachable!(),
                }
            }
        }
    }
    true
}

/// Converts IEEE 754 binary16 half-float to `f32` without `unsafe`.
#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal half-float
            let mut m = mant;
            let mut e = 113u32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

#[inline]
fn f16_to_u8_clamped(bits: u16) -> u8 {
    let v = f16_to_f32(bits);
    if v.is_nan() || v <= 0.0 {
        0
    } else if v >= 1.0 {
        255
    } else {
        (v * 255.0 + 0.5) as u8
    }
}

/// Converts `rows` of `width` `DXGI_FORMAT_R10G10B10A2_UNORM` pixels into
/// `DXGI_FORMAT_B8G8R8A8_UNORM` using a linear-clamp SDR fallback (8-bit
/// truncation via `>> 2`, without PQ/ST.2084 EOTF or tone mapping; zero
/// `unsafe`). Returns `false` if any slice/stride is too small for the
/// requested geometry.
pub fn rgb10a2_to_bgra8_rows(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    width: usize,
    rows: usize,
) -> bool {
    let Some(row_bytes) = width.checked_mul(4) else {
        return false;
    };
    if row_bytes == 0 || rows == 0 {
        return true;
    }
    if dst_stride < row_bytes || src_stride < row_bytes {
        return false;
    }
    let Some(dst_need) = (rows - 1)
        .checked_mul(dst_stride)
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return false;
    };
    let Some(src_need) = (rows - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return false;
    };
    if dst.len() < dst_need || src.len() < src_need {
        return false;
    }
    for y in 0..rows {
        let Some(srow) = src.get(y * src_stride..y * src_stride + row_bytes) else {
            return false;
        };
        let Some(drow) = dst.get_mut(y * dst_stride..y * dst_stride + row_bytes) else {
            return false;
        };
        for (&sp, dp) in srow
            .as_chunks::<4>()
            .0
            .iter()
            .zip(drow.as_chunks_mut::<4>().0.iter_mut())
        {
            let p = u32::from_le_bytes(sp);
            let r = ((p & 0x03FF) >> 2) as u8;
            let g = (((p >> 10) & 0x03FF) >> 2) as u8;
            let b = (((p >> 20) & 0x03FF) >> 2) as u8;
            let a = ((p >> 30) * 85) as u8;
            *dp = [b, g, r, a];
        }
    }
    true
}

/// Converts `rows` of `width` `DXGI_FORMAT_R16G16B16A16_FLOAT` pixels into
/// `DXGI_FORMAT_B8G8R8A8_UNORM` using a linear-clamp SDR fallback (clamped to
/// `[0.0, 1.0]`, NaN-safe, without PQ/ST.2084 EOTF or tone mapping; zero
/// `unsafe`). Returns `false` if any slice/stride is too small for the
/// requested geometry.
pub fn rgba16f_to_bgra8_rows(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    width: usize,
    rows: usize,
) -> bool {
    let Some(dst_row_bytes) = width.checked_mul(4) else {
        return false;
    };
    let Some(src_row_bytes) = width.checked_mul(8) else {
        return false;
    };
    if width == 0 || rows == 0 {
        return true;
    }
    if dst_stride < dst_row_bytes || src_stride < src_row_bytes {
        return false;
    }
    let Some(dst_need) = (rows - 1)
        .checked_mul(dst_stride)
        .and_then(|v| v.checked_add(dst_row_bytes))
    else {
        return false;
    };
    let Some(src_need) = (rows - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(src_row_bytes))
    else {
        return false;
    };
    if dst.len() < dst_need || src.len() < src_need {
        return false;
    }
    for y in 0..rows {
        let Some(srow) = src.get(y * src_stride..y * src_stride + src_row_bytes) else {
            return false;
        };
        let Some(drow) = dst.get_mut(y * dst_stride..y * dst_stride + dst_row_bytes) else {
            return false;
        };
        for (&sp, dp) in srow
            .as_chunks::<8>()
            .0
            .iter()
            .zip(drow.as_chunks_mut::<4>().0.iter_mut())
        {
            let r = u16::from_le_bytes([sp[0], sp[1]]);
            let g = u16::from_le_bytes([sp[2], sp[3]]);
            let b = u16::from_le_bytes([sp[4], sp[5]]);
            let a = u16::from_le_bytes([sp[6], sp[7]]);
            *dp = [
                f16_to_u8_clamped(b),
                f16_to_u8_clamped(g),
                f16_to_u8_clamped(r),
                f16_to_u8_clamped(a),
            ];
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_swizzle(p: u32) -> u32 {
        (p & 0xff00_ff00u32) | ((p & 0xffu32) << 16) | ((p >> 16) & 0xffu32)
    }

    fn pixel_bytes(pixels: &[u32]) -> Vec<u8> {
        pixels.iter().flat_map(|p| p.to_ne_bytes()).collect()
    }

    fn bytes_pixels(bytes: &[u8]) -> Vec<u32> {
        bytes
            .chunks(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn copy_kernel_resolution_uses_total_bytes_and_features() {
        // 800x600 (3,200 B/row < 4096) with padded 3,328 B pitch: total
        // 1,920,000 bytes takes AVX2 when cached and enabled.
        let total = 800usize * 600 * 4;
        assert_eq!(
            resolve_copy_kernel(total, true, false, true, true, false),
            CopyKernel::Avx2
        );
        assert_eq!(
            resolve_copy_kernel(total, true, false, true, true, true),
            CopyKernel::Avx2Nt
        );
        assert_eq!(
            resolve_copy_kernel(total, true, false, false, true, false),
            CopyKernel::Slice
        );
        assert_eq!(
            resolve_copy_kernel(total, true, true, true, true, true),
            CopyKernel::Sse41Wc
        );
        // Small and huge totals stay on the plain slice copy.
        assert_eq!(
            resolve_copy_kernel(4095, true, false, true, true, false),
            CopyKernel::Slice
        );
        assert_eq!(
            resolve_copy_kernel(4096, true, false, true, true, false),
            CopyKernel::Avx2
        );
        assert_eq!(
            resolve_copy_kernel((16 << 20) + 1, true, false, true, true, false),
            CopyKernel::Slice
        );
        // NT threshold is 1 MiB on the total transfer.
        assert_eq!(
            resolve_copy_kernel(NT_MIN_BYTES - 1, true, false, true, true, true),
            CopyKernel::Avx2
        );
        assert_eq!(
            resolve_copy_kernel(NT_MIN_BYTES, true, false, true, true, true),
            CopyKernel::Avx2Nt
        );
        // Missing AVX2 feature forces the fallback even for a big block.
        assert_eq!(
            resolve_copy_kernel(NT_MIN_BYTES, true, false, true, false, true),
            CopyKernel::Slice
        );
    }

    #[test]
    fn swizzle_and_fused_kernel_resolution() {
        assert_eq!(
            resolve_swizzle_kernel(1024, true, true, false),
            SwizzleKernel::Avx2
        );
        assert_eq!(
            resolve_swizzle_kernel(NT_MIN_BYTES, true, true, true),
            SwizzleKernel::Avx2Nt
        );
        assert_eq!(
            resolve_swizzle_kernel(1024, false, true, true),
            SwizzleKernel::Ssse3
        );
        assert_eq!(
            resolve_swizzle_kernel(1024, false, false, true),
            SwizzleKernel::Scalar
        );
        assert_eq!(resolve_fused_kernel(0, true, true, true), FusedKernel::TwoPass);
        assert_eq!(
            resolve_fused_kernel(4096, true, true, true),
            FusedKernel::Avx2Wc
        );
        assert_eq!(
            resolve_fused_kernel(4096, false, true, true),
            FusedKernel::Sse41Wc
        );
        assert_eq!(
            resolve_fused_kernel(4096, true, true, false),
            FusedKernel::TwoPass
        );
    }

    #[test]
    fn swizzle_matches_scalar_reference_all_widths() {
        for pixels in 0..=37usize {
            let src: Vec<u32> = (0..pixels as u32)
                .map(|i| i.wrapping_mul(0x0101_0101) ^ 0x1234_5678)
                .collect();
            let src_bytes = pixel_bytes(&src);
            for _ in 0..2 {
                let mut dst = vec![0xDEAD_BEEFu32; pixels];
                let mut dst_bytes = pixel_bytes(&dst);
                assert!(swizzle_rgba_bgra(&mut dst_bytes, &src_bytes));
                dst = bytes_pixels(&dst_bytes);
                for i in 0..pixels {
                    assert_eq!(dst[i], ref_swizzle(src[i]), "pixels={pixels} i={i}");
                }
            }
        }
    }

    #[test]
    fn swizzle_in_place_alias() {
        let pixels = 33usize;
        let orig: Vec<u32> = (0..pixels as u32)
            .map(|i| 0x0403_0201u32.wrapping_add(i * 0x0101_0101))
            .collect();
        let mut buf = pixel_bytes(&orig);
        assert!(swizzle_rgba_bgra_in_place(&mut buf));
        let got = bytes_pixels(&buf);
        for i in 0..pixels {
            assert_eq!(got[i], ref_swizzle(orig[i]), "i={i}");
        }
    }

    #[test]
    fn ssse3_and_scalar_agree() {
        if !have_ssse3() {
            return;
        }
        let pixels = 129usize;
        let src: Vec<u32> = (0..pixels as u32).map(|i| i.wrapping_mul(2654435761)).collect();
        let src_bytes = pixel_bytes(&src);
        let mut a_bytes = pixel_bytes(&vec![0u32; pixels]);
        let mut b_bytes = pixel_bytes(&vec![0u32; pixels]);
        // SAFETY: both buffers hold `pixels` 4-byte pixels; SSSE3 detected.
        unsafe {
            swizzle_row_scalar(&mut a_bytes, &src_bytes);
            swizzle_row_ssse3(&mut b_bytes, &src_bytes);
        }
        assert_eq!(a_bytes, b_bytes);
    }

    #[test]
    fn avx2_swizzle_matches_scalar_all_widths_and_alignments() {
        if !have_avx2() {
            return;
        }
        for pixels in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 65, 129] {
            let src: Vec<u32> = (0..pixels as u32)
                .map(|i| i.wrapping_mul(2654435761) ^ 0x5a5a_1e1e)
                .collect();
            let src_bytes = pixel_bytes(&src);
            for offset in [0usize, 1, 2, 3, 4] {
                let mut src_buf = vec![0xA5u8; pixels * 4 + offset];
                src_buf[offset..].copy_from_slice(&src_bytes);
                let mut dst_buf = vec![0xEEu8; pixels * 4 + offset];
                let (dst_slice, src_slice) = (&mut dst_buf[offset..], &src_buf[offset..]);
                // SAFETY: slices hold `pixels` pixels and AVX2 is detected.
                unsafe {
                    swizzle_row_avx2(dst_slice, src_slice);
                    swizzle_row_avx2_nt(dst_slice, src_slice);
                }
                nt_fence();
                let got = bytes_pixels(dst_slice);
                for i in 0..pixels {
                    assert_eq!(
                        got[i],
                        ref_swizzle(src[i]),
                        "pixels={pixels} offset={offset} i={i}"
                    );
                }
                // in-place matches too
                let mut ip_buf = vec![0x77u8; pixels * 4 + offset];
                ip_buf[offset..].copy_from_slice(&src_bytes);
                // SAFETY: slice holds `pixels` pixels and AVX2 is detected.
                unsafe { swizzle_row_avx2_in_place(&mut ip_buf[offset..]) };
                let got_ip = bytes_pixels(&ip_buf[offset..]);
                for i in 0..pixels {
                    assert_eq!(
                        got_ip[i],
                        ref_swizzle(src[i]),
                        "in-place pixels={pixels} offset={offset} i={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn copy_from_gpu_matches_memcpy_all_alignments() {
        let mut buf = vec![0u8; 512];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = (i * 37 + 11) as u8;
        }
        for src_off in 0..16usize {
            for len in [0usize, 1, 15, 16, 17, 63, 64, 65, 127, 128, 199, 300] {
                if src_off + len > buf.len() {
                    continue;
                }
                let mut dst = vec![0xAAu8; len + 1];
                assert!(copy_from_gpu(&mut dst[..len], &buf[src_off..src_off + len]));
                assert!(
                    dst[..len].iter().eq(buf[src_off..src_off + len].iter()),
                    "off={src_off} len={len}"
                );
                assert_eq!(dst[len], 0xAA);
            }
        }
    }

    #[test]
    fn copy_avx2_matches_memcpy_all_alignments() {
        if !have_avx2() {
            return;
        }
        let mut buf = vec![0u8; 1024];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = (i * 53 + 7) as u8;
        }
        for src_off in 0..32usize {
            for dst_off in [0usize, 1, 7, 16, 31, 32] {
                for len in [0usize, 1, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 199, 511] {
                    if src_off + len > buf.len() {
                        continue;
                    }
                    let mut dst_buf = vec![0xAAu8; len + dst_off + 1];
                    let dst = &mut dst_buf[dst_off..dst_off + len];
                    // SAFETY: dst and src slice have len bytes; AVX2 detected.
                    unsafe { copy_avx2(dst, &buf[src_off..src_off + len]) };
                    assert!(
                        dst.iter().eq(buf[src_off..src_off + len].iter()),
                        "off={src_off} len={len}"
                    );
                    dst_buf[..dst_off].iter().for_each(|&b| assert_eq!(b, 0xAA));
                    assert_eq!(dst_buf[dst_off + len], 0xAA);

                    let mut nt_buf = vec![0xBBu8; len + dst_off + 1];
                    let nt_dst = &mut nt_buf[dst_off..dst_off + len];
                    // SAFETY: nt_dst and src slice have len bytes; AVX2 detected.
                    unsafe { copy_avx2_nt(nt_dst, &buf[src_off..src_off + len]) };
                    nt_fence();
                    assert!(
                        nt_dst.iter().eq(buf[src_off..src_off + len].iter()),
                        "nt off={src_off} len={len}"
                    );
                    nt_buf[..dst_off].iter().for_each(|&b| assert_eq!(b, 0xBB));
                    assert_eq!(nt_buf[dst_off + len], 0xBB);
                }
            }
        }
    }

    #[test]
    fn copy_rows_narrow_padded_matches_naive() {
        // Narrow windows (<1024 px) with 256-byte-padded pitch, odd strides,
        // unaligned buffer offsets, zero width and bad geometry.
        for (width, height, pitch_align) in [
            (800usize, 600usize, 256usize), // 3200 B/row < 4096
            (960, 1080, 256),               // 3840 B/row < 4096
            (1024, 16, 256),
            (13, 7, 7), // odd arithmetic
        ] {
            let row_bytes = width * 4;
            let src_stride = row_bytes.div_ceil(pitch_align) * pitch_align;
            let dst_stride = row_bytes;
            let src_len = (height - 1) * src_stride + row_bytes;
            let src: Vec<u8> = (0..src_len).map(|i| (i * 29 + 3) as u8).collect();
            let mut dst = vec![0u8; height * dst_stride];
            assert!(copy_rows(&mut dst, dst_stride, &src, src_stride, row_bytes, height));
            for y in 0..height {
                let a = &dst[y * dst_stride..y * dst_stride + row_bytes];
                let b = &src[y * src_stride..y * src_stride + row_bytes];
                assert_eq!(a, b, "width={width} y={y}");
            }
            // Unaligned slices (offset by 3 bytes) still copy correctly.
            let mut src_off = vec![0u8; src_len + 3];
            src_off[3..].copy_from_slice(&src);
            let mut dst_off = vec![0xCCu8; height * dst_stride + 3];
            assert!(copy_rows(
                &mut dst_off[3..],
                dst_stride,
                &src_off[3..],
                src_stride,
                row_bytes,
                height
            ));
            for y in 0..height {
                let a = &dst_off[3 + y * dst_stride..3 + y * dst_stride + row_bytes];
                let b = &src_off[3 + y * src_stride..3 + y * src_stride + row_bytes];
                assert_eq!(a, b, "unaligned width={width} y={y}");
            }
            dst_off.iter().take(3).for_each(|&b| assert_eq!(b, 0xCC));
        }
        // zero width / zero rows / overflow / bad strides
        assert!(copy_rows(&mut [], 0, &[], 0, 0, 0));
        assert!(copy_rows(&mut [0u8; 8], 8, &[0u8; 24], 8, 0, 3));
        assert!(!copy_rows(&mut [0u8; 4], 4, &[0u8; 4], 4, 4, usize::MAX));
        assert!(!copy_rows(&mut [0u8; 4], 3, &[0u8; 4], 4, 4, 1));
    }

    #[test]
    fn swizzle_rows_narrow_and_contiguous_fast_paths() {
        // 800x600 RGBA with padded pitch and contiguous dst.
        let width = 800usize;
        let height = 4usize;
        let row_bytes = width * 4;
        let src_stride = row_bytes.div_ceil(256) * 256;
        let src_pixels: Vec<u32> = (0..width * height)
            .map(|i| (i as u32).wrapping_mul(2654435761) ^ 0x0a0b_0c0d)
            .collect();
        let src_px_bytes = pixel_bytes(&src_pixels);
        let mut src = vec![0xA5u8; (height - 1) * src_stride + row_bytes];
        for y in 0..height {
            src[y * src_stride..y * src_stride + row_bytes]
                .copy_from_slice(&src_px_bytes[y * row_bytes..(y + 1) * row_bytes]);
        }
        let mut dst = vec![0u8; height * row_bytes];
        assert!(swizzle_rows(&mut dst, row_bytes, &src, src_stride, row_bytes, height));
        let got = bytes_pixels(&dst);
        for i in 0..src_pixels.len() {
            assert_eq!(got[i], ref_swizzle(src_pixels[i]), "i={i}");
        }
        // in-place padded rows
        let mut padded = vec![0x55u8; height * src_stride];
        for y in 0..height {
            padded[y * src_stride..y * src_stride + row_bytes]
                .copy_from_slice(&src_px_bytes[y * row_bytes..(y + 1) * row_bytes]);
        }
        assert!(swizzle_rows_in_place(&mut padded, src_stride, row_bytes, height));
        for y in 0..height {
            let a = bytes_pixels(&padded[y * src_stride..y * src_stride + row_bytes]);
            let b = bytes_pixels(&src_px_bytes[y * row_bytes..(y + 1) * row_bytes]);
            for i in 0..width {
                assert_eq!(a[i], ref_swizzle(b[i]), "row={y} i={i}");
            }
            assert_eq!(padded[y * src_stride + row_bytes], 0x55);
        }
        // contiguous strided API (stride == row_bytes) uses the single-call fast path
        let mut dst2 = vec![0u8; height * row_bytes];
        assert!(swizzle_rows(&mut dst2, row_bytes, &src_px_bytes, row_bytes, row_bytes, height));
        assert_eq!(dst2, dst);
        let mut ip2 = src_px_bytes.clone();
        assert!(swizzle_rows_in_place(&mut ip2, row_bytes, row_bytes, height));
        assert_eq!(ip2, dst);
    }

    #[test]
    fn fused_copy_swizzle_matches_copy_then_swizzle() {
        // Compare fused SSE4.1/AVX2 kernels byte-for-byte with copy + scalar
        // swizzle across sizes incl. tails, both source pixel layouts (RGBA and
        // BGRA-like patterns), and unaligned row starts.
        for pixels in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 130] {
            for pat in [0x1122_3344u32, 0x0103_0507u32] {
                let src_px: Vec<u32> = (0..pixels as u32)
                    .map(|i| pat.wrapping_add(i.wrapping_mul(0x0001_0101)))
                    .collect();
                let src_bytes = pixel_bytes(&src_px);
                for offset in [0usize, 1, 2, 3, 4, 8, 12, 31] {
                    let mut src_buf = vec![0x99u8; pixels * 4 + offset + 8];
                    src_buf[offset..offset + pixels * 4].copy_from_slice(&src_bytes);
                    let mut naive = vec![0xEEu8; pixels * 4];
                    swizzle_row_scalar(&mut naive, &src_bytes);

                    let mut sse_buf = vec![0xEEu8; pixels * 4];
                    if have_sse41() {
                        // SAFETY: buf/slice hold `pixels` pixels; SSE4.1 detected.
                        unsafe {
                            copy_swizzle_row_sse41_wc(
                                &mut sse_buf,
                                &src_buf[offset..offset + pixels * 4],
                            );
                        }
                        assert_eq!(sse_buf, naive, "sse pixels={pixels} off={offset}");
                    }
                    let mut avx_buf = vec![0xEEu8; pixels * 4];
                    if have_avx2() {
                        // SAFETY: buf/slice hold `pixels` pixels; AVX2 detected.
                        unsafe {
                            copy_swizzle_row_avx2_wc(
                                &mut avx_buf,
                                &src_buf[offset..offset + pixels * 4],
                            );
                        }
                        assert_eq!(avx_buf, naive, "avx pixels={pixels} off={offset}");
                    }
                }
            }
        }
    }

    #[test]
    fn copy_swizzle_rows_padded_matches_two_pass() {
        // Public fused entry point, including padded source pitch/odd stride.
        // On this host gpu_memory_uncached() is false, so the public call takes
        // the TwoPass fallback; force-test the kernels via the row test above.
        let rows = 3usize;
        let row_bytes = 8usize;
        let src_stride = 13usize;
        let src_pixels: Vec<u32> = (0..6u32)
            .map(|i| i.wrapping_mul(0x0101_0101) ^ 0x0f0e_0d0c)
            .collect();
        let src_px_bytes = pixel_bytes(&src_pixels);
        let mut src = vec![0xA5u8; (rows - 1) * src_stride + row_bytes];
        for y in 0..rows {
            src[y * src_stride..y * src_stride + row_bytes]
                .copy_from_slice(&src_px_bytes[y * row_bytes..(y + 1) * row_bytes]);
        }
        let mut dst = vec![0u8; rows * row_bytes];
        assert!(copy_swizzle_rows(&mut dst, row_bytes, &src, src_stride, row_bytes, rows));
        let got = bytes_pixels(&dst);
        for i in 0..src_pixels.len() {
            assert_eq!(got[i], ref_swizzle(src_pixels[i]), "i={i}");
        }
        // in-place padded rows path through the fallback
        let mut dst2 = vec![0xDDu8; rows * 11];
        assert!(copy_swizzle_rows(&mut dst2, 11, &src, src_stride, row_bytes, rows));
        for y in 0..rows {
            let a = bytes_pixels(&dst2[y * 11..y * 11 + row_bytes]);
            for i in 0..2 {
                assert_eq!(a[i], ref_swizzle(src_pixels[y * 2 + i]), "row={y} i={i}");
            }
            assert_eq!(dst2[y * 11 + 11 - 1], 0xDD, "padding untouched row={y}");
        }
        assert!(!copy_swizzle_rows(&mut dst, 4, &src, src_stride, row_bytes, rows));
        assert!(!copy_swizzle_rows(&mut dst, row_bytes, &src, 7, row_bytes, rows));
    }

    #[test]
    fn host_memory_latch_does_not_cache_unknown() {
        assert_eq!(host_memory_state(HOST_MEMORY_UNKNOWN), None);
        assert_eq!(host_memory_state(HOST_MEMORY_CACHED), Some(false));
        assert_eq!(host_memory_state(HOST_MEMORY_UNCACHED), Some(true));
        assert_eq!(
            host_memory_observation(b"write-combined"),
            (HOST_MEMORY_UNCACHED, true)
        );
        assert_eq!(
            host_memory_observation(b"cached"),
            (HOST_MEMORY_CACHED, false)
        );
    }

    #[test]
    fn swizzle_kernels_accept_unaligned_buffers() {
        let pixels = 37usize;
        let src: Vec<u32> = (0..pixels as u32)
            .map(|i| i.wrapping_mul(0x0101_0101) ^ 0x89ab_cdef)
            .collect();
        let src_bytes = pixel_bytes(&src);
        for offset in [1usize, 2, 3] {
            let mut src_buf = vec![0u8; pixels * 4 + offset];
            src_buf[offset..].copy_from_slice(&src_bytes);
            for kernel in 0..3 {
                let mut dst_buf = vec![0xEEu8; pixels * 4 + offset];
                let (dst_slice, src_slice) = (&mut dst_buf[offset..], &src_buf[offset..]);
                if kernel == 0 {
                    swizzle_row_scalar(dst_slice, src_slice);
                } else if kernel == 1 {
                    if !have_ssse3() {
                        swizzle_row_scalar(dst_slice, src_slice);
                    } else {
                        // SAFETY: slices hold `pixels` pixels; SSSE3 detected.
                        unsafe { swizzle_row_ssse3(dst_slice, src_slice) };
                    }
                } else if have_avx2() {
                    // SAFETY: slices hold `pixels` pixels; AVX2 detected.
                    unsafe { swizzle_row_avx2(dst_slice, src_slice) };
                } else {
                    swizzle_row_scalar(dst_slice, src_slice);
                }
                let got = bytes_pixels(dst_slice);
                for i in 0..pixels {
                    assert_eq!(
                        got[i],
                        ref_swizzle(src[i]),
                        "kernel={kernel} offset={offset} i={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn copy_from_gpu_plain_path_matches() {
        let src: Vec<u8> = (0..257u32).map(|i| i as u8).collect();
        let mut dst = vec![0u8; src.len()];
        assert!(copy_from_gpu(&mut dst, &src));
        assert_eq!(dst, src);
    }

    #[test]
    fn copy_rows_handles_zero_wide_odd_stride_and_bounds() {
        assert!(copy_rows(&mut [], 0, &[], 0, 0, 0));
        assert!(copy_rows(&mut [], 0, &[], 0, 0, 3));
        assert!(copy_rows(&mut [], 0, &[1, 2, 3], 0, 0, 3));
        // rows with padded odd source stride (5 bytes of data, stride 7)
        let src: Vec<u8> = (0..21u32).map(|i| i as u8).collect();
        let mut dst = vec![0u8; 15];
        assert!(copy_rows(&mut dst, 5, &src, 7, 5, 3));
        for y in 0..3 {
            assert_eq!(
                &dst[y * 5..y * 5 + 5],
                &src[y * 7..y * 7 + 5],
                "row {y}"
            );
        }
        // insufficient dst / stride narrower than the row are rejected
        let mut short = vec![0u8; 14];
        assert!(!copy_rows(&mut short, 5, &src, 7, 5, 3));
        assert!(!copy_rows(&mut dst, 4, &src, 7, 5, 3));
        assert!(!copy_rows(&mut dst, 5, &src, 7, 5, 4));
        // destination longer than source is allowed (source is the length)
        let mut long_dst = vec![0xCCu8; 20];
        assert!(copy_rows(&mut long_dst, 5, &src, 7, 5, 3));
        assert_eq!(long_dst[15..], [0xCC; 5]);
    }

    #[test]
    fn swizzle_rows_odd_stride_unaligned_source() {
        // 2 pixels (8 bytes) per row, source stride 13 (odd, unaligned rows)
        let src_pixels: Vec<u32> = (0..6u32)
            .map(|i| i.wrapping_mul(0x0101_0101) ^ 0x0f0e_0d0c)
            .collect();
        let src_px_bytes = pixel_bytes(&src_pixels);
        let rows = 3usize;
        let row_bytes = 8usize;
        let src_stride = 13usize;
        let mut src = vec![0xA5u8; (rows - 1) * src_stride + row_bytes];
        for y in 0..rows {
            src[y * src_stride..y * src_stride + row_bytes]
                .copy_from_slice(&src_px_bytes[y * row_bytes..(y + 1) * row_bytes]);
        }
        let mut dst = vec![0u8; rows * row_bytes];
        assert!(swizzle_rows(&mut dst, row_bytes, &src, src_stride, row_bytes, rows));
        let got = bytes_pixels(&dst);
        for i in 0..src_pixels.len() {
            assert_eq!(got[i], ref_swizzle(src_pixels[i]), "i={i}");
        }
        // padding bytes untouched
        assert_eq!(dst.len(), rows * row_bytes);

        // in-place padded rows
        let mut padded = vec![0u8; rows * src_stride];
        for y in 0..rows {
            padded[y * src_stride..y * src_stride + row_bytes]
                .copy_from_slice(&src_px_bytes[y * row_bytes..(y + 1) * row_bytes]);
        }
        assert!(swizzle_rows_in_place(&mut padded, src_stride, row_bytes, rows));
        for y in 0..rows {
            let a = bytes_pixels(
                &padded[y * src_stride..y * src_stride + row_bytes],
            );
            let b = bytes_pixels(&src_px_bytes[y * row_bytes..(y + 1) * row_bytes]);
            for i in 0..2 {
                assert_eq!(a[i], ref_swizzle(b[i]), "row={y} i={i}");
            }
            assert_eq!(padded[y * src_stride + row_bytes], 0);
        }
        assert!(!swizzle_rows(&mut dst, row_bytes, &src, 7, row_bytes, rows));
        assert!(!swizzle_rows_in_place(&mut dst[..8], 7, 8, 2));
    }

    #[test]
    fn read_pixel_checks_bounds() {
        let buf = [1u8, 2, 3, 4, 5];
        assert_eq!(read_pixel(&buf, 0), Some(u32::from_ne_bytes([1, 2, 3, 4])));
        assert_eq!(read_pixel(&buf, 1), Some(u32::from_ne_bytes([2, 3, 4, 5])));
        assert_eq!(read_pixel(&buf, 2), None);
        assert_eq!(read_pixel(&[], 0), None);
        assert_eq!(read_pixel(&buf, usize::MAX), None);
    }

    #[test]
    fn rgb10a2_to_bgra8_converts_primaries_alpha_and_bounds() {
        // R=1023, G=0, B=0, A=3 -> BGRA [0, 0, 255, 255]
        let red: u32 = 1023 | (3 << 30);
        // R=0, G=512, B=1023, A=1 -> BGRA [255, 128, 0, 85]
        let cyan: u32 = (512 << 10) | (1023 << 20) | (1 << 30);
        let mut src = Vec::new();
        src.extend_from_slice(&red.to_le_bytes());
        src.extend_from_slice(&cyan.to_le_bytes());
        let mut dst = vec![0u8; 8];
        assert!(rgb10a2_to_bgra8_rows(&mut dst, 8, &src, 8, 2, 1));
        assert_eq!(dst, [0, 0, 255, 255, 255, 128, 0, 85]);
        assert!(!rgb10a2_to_bgra8_rows(&mut dst[..4], 4, &src, 8, 2, 1));

        // Zero dimensions succeed without touching slices.
        assert!(rgb10a2_to_bgra8_rows(&mut [], 0, &[], 0, 0, 0));
        assert!(rgb10a2_to_bgra8_rows(&mut [], 0, &[], 0, 0, 2));
        assert!(rgb10a2_to_bgra8_rows(&mut [], 0, &[], 0, 2, 0));

        // Multi-row padded strides preserve padding bytes.
        let mut padded_src = vec![0xAAu8; 12 + 8];
        padded_src[0..4].copy_from_slice(&red.to_le_bytes());
        padded_src[4..8].copy_from_slice(&cyan.to_le_bytes());
        padded_src[12..16].copy_from_slice(&cyan.to_le_bytes());
        padded_src[16..20].copy_from_slice(&red.to_le_bytes());
        let mut padded_dst = vec![0x55u8; 16 + 8];
        assert!(rgb10a2_to_bgra8_rows(&mut padded_dst, 16, &padded_src, 12, 2, 2));
        assert_eq!(&padded_dst[0..8], &[0, 0, 255, 255, 255, 128, 0, 85]);
        assert_eq!(&padded_dst[8..16], &[0x55; 8]);
        assert_eq!(&padded_dst[16..24], &[255, 128, 0, 85, 0, 0, 255, 255]);
    }

    #[test]
    fn rgba16f_to_bgra8_converts_clamps_and_handles_nan() {
        let mut src = Vec::new();
        // Pixel 0: R=1.0 (0x3C00), G=0.5 (0x3800), B=2.0 (0x4000), A=1.0 (0x3C00)
        // -> BGRA [255, 128, 255, 255]
        for h in [0x3C00u16, 0x3800u16, 0x4000u16, 0x3C00u16] {
            src.extend_from_slice(&h.to_le_bytes());
        }
        // Pixel 1: R=-1.0 (0xBC00), G=NaN (0x7E00), B=0.0 (0x0000), A=0.0 (0x0000)
        // -> BGRA [0, 0, 0, 0]
        for h in [0xBC00u16, 0x7E00u16, 0x0000u16, 0x0000u16] {
            src.extend_from_slice(&h.to_le_bytes());
        }
        let mut dst = vec![0u8; 8];
        assert!(rgba16f_to_bgra8_rows(&mut dst, 8, &src, 16, 2, 1));
        assert_eq!(dst, [255, 128, 255, 255, 0, 0, 0, 0]);
        assert!(!rgba16f_to_bgra8_rows(&mut dst[..4], 4, &src, 16, 2, 1));

        // Subnormals, +/-Inf, and -0.0 edge values.
        assert_eq!(f16_to_u8_clamped(0x0001), 0); // smallest positive subnormal
        assert_eq!(f16_to_u8_clamped(0x03FF), 0); // largest subnormal (< 6.1e-5)
        assert_eq!(f16_to_u8_clamped(0x7C00), 255); // +Inf clamps to 1.0
        assert_eq!(f16_to_u8_clamped(0xFC00), 0); // -Inf clamps to 0.0
        assert_eq!(f16_to_u8_clamped(0x8000), 0); // -0.0 -> 0

        // Zero dimensions succeed without touching slices.
        assert!(rgba16f_to_bgra8_rows(&mut [], 0, &[], 0, 0, 0));
        assert!(rgba16f_to_bgra8_rows(&mut [], 0, &[], 0, 0, 2));
        assert!(rgba16f_to_bgra8_rows(&mut [], 0, &[], 0, 2, 0));

        // Multi-row padded strides preserve padding bytes.
        let mut padded_src = vec![0xAAu8; 24 + 16];
        padded_src[0..16].copy_from_slice(&src);
        padded_src[24..32].copy_from_slice(&src[8..16]);
        padded_src[32..40].copy_from_slice(&src[0..8]);
        let mut padded_dst = vec![0x55u8; 16 + 8];
        assert!(rgba16f_to_bgra8_rows(
            &mut padded_dst,
            16,
            &padded_src,
            24,
            2,
            2
        ));
        assert_eq!(&padded_dst[0..8], &[255, 128, 255, 255, 0, 0, 0, 0]);
        assert_eq!(&padded_dst[8..16], &[0x55; 8]);
        assert_eq!(&padded_dst[16..24], &[0, 0, 0, 0, 255, 128, 255, 255]);
    }
}
