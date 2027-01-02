//! Framebuffer present: synchronous staging readback and the asynchronous
//! ring/fence worker that hands finished frames to the KMD's 2D framebuffer
//! (VIOGPU_FB_PRESENT).
//!
//! Port of `vgpuFb*`, `vgpu_fb_*` and `vgpu_blob_scanout` callers from
//! `vgpu_triton_backend.c`.

use core::ffi::c_void;
use core::mem::{size_of, zeroed};
use core::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Condvar, Mutex};

use vgpu3d_abi::triton as tr;
use vgpu3d_abi::wddm_hw as wh;

use crate::com::{self, ComPtr};
use crate::os::ThreadHandle;
use crate::tr_log;
use crate::winapi::{self, failed, Guid, HRESULT};

const VGPU_FB_RING: usize = 3;

/// `RECT` layout used for DXGI dirty rects.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// How this process's presents reach the host scanout, derived once from the
/// runtime configuration instead of branching on `fb_mode()` in hot paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PresenterMode {
    /// State before the first present has configured the staging texture.
    Unknown,
    /// Async ring/fence worker (or synchronous analytic-copy fallback).
    RdpBlt,
    /// Remote-desktop style GetFrameBuffer present through the staging copy.
    RdpGetFrameBuffer,
    /// Scanout-blob present handled by the KMD; the UMD present path returns.
    NormalFlip,
}

impl PresenterMode {
    /// Derives the presenter mode from the two runtime switches. `Unknown` is
    /// only the initial `FbState` sentinel and is never derived.
    pub(crate) fn from_runtime(scanout_blob: bool, async_ready: bool) -> Self {
        if scanout_blob {
            Self::NormalFlip
        } else if async_ready {
            Self::RdpBlt
        } else {
            Self::RdpGetFrameBuffer
        }
    }

    pub(crate) fn is_async(self) -> bool {
        matches!(self, Self::RdpBlt)
    }
}

/// Present region in frame coordinates: top-left origin, x increasing right
/// and y increasing down (D3D11 box convention). Both the full-frame and the
/// dirty-rect paths normalise through this one type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PresentRegion {
    pub(crate) x0: i32,
    pub(crate) y0: i32,
    pub(crate) x1: i32,
    pub(crate) y1: i32,
}

impl PresentRegion {
    pub(crate) fn full(width: u32, height: u32) -> Option<Self> {
        if width == 0 || height == 0 {
            None
        } else {
            Some(Self {
                x0: 0,
                y0: 0,
                x1: width as i32,
                y1: height as i32,
            })
        }
    }

    /// Bounding box of `rects`, clipped to `width`x`height` exactly like the
    /// old inline loop (including ignoring inverted/empty rects).
    pub(crate) fn from_rects(rects: &[Rect], width: u32, height: u32) -> Option<Self> {
        if width == 0 || height == 0 || rects.is_empty() {
            return None;
        }
        let w = width as i32;
        let h = height as i32;
        let mut x0 = w;
        let mut y0 = h;
        let mut x1 = 0;
        let mut y1 = 0;
        for r in rects {
            x0 = x0.min(r.left.max(0));
            y0 = y0.min(r.top.max(0));
            x1 = x1.max(r.right.min(w));
            y1 = y1.max(r.bottom.min(h));
        }
        if x1 <= x0 || y1 <= y0 {
            None
        } else {
            Some(Self { x0, y0, x1, y1 })
        }
    }

    pub(crate) fn width(&self) -> u32 {
        (self.x1 - self.x0).max(0) as u32
    }

    pub(crate) fn height(&self) -> u32 {
        (self.y1 - self.y0).max(0) as u32
    }

    pub(crate) fn area(&self) -> u64 {
        self.width() as u64 * self.height() as u64
    }

    /// Smallest region containing both `self` and `other`.
    pub(crate) fn union(self, other: Self) -> Self {
        Self {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0
    }

    pub(crate) fn to_box(self) -> tr::D3D11_BOX {
        // SAFETY: zero-initialises this POD C struct/stack buffer.
        let mut b: tr::D3D11_BOX = unsafe { zeroed() };
        b.left = self.x0 as u32;
        b.top = self.y0 as u32;
        b.front = 0;
        b.right = self.x1 as u32;
        b.bottom = self.y1 as u32;
        b.back = 1;
        b
    }
}

/// Phase D #9: small per-resource `D3D11_TEXTURE2D_DESC` cache shared by
/// `vgpuBltSource` and `fb_present_locked`.
///
/// Entries are keyed by the owning `TRITON_RESOURCE` address and the queried
/// resource pointer, and are dropped by `desc_cache_invalidate` in
/// `blt::release_source` (`tritonDestroyResource` calls `vgpuBltSourceRelease`
/// before the resource memory can be reused). A lookup additionally checks the
/// cached shape against the live `TRITON_RESOURCE`'s Width/Height/Format and
/// SampleDesc.Count, so a swapchain change or a recycled address can never
/// return a stale descriptor. Kill switch: `BltDescCache=0` /
/// `VGPU_BLT_DESC_CACHE=0` restores the pre-9130 QueryInterface + GetDesc path.
const DESC_CACHE_SLOTS: usize = 8;

#[derive(Clone, Copy)]
struct DescCacheEntry {
    owner: usize,
    res: usize,
    desc: tr::D3D11_TEXTURE2D_DESC,
}

struct DescCache {
    entries: [Option<DescCacheEntry>; DESC_CACHE_SLOTS],
    next: usize,
}

static DESC_CACHE: Mutex<DescCache> = Mutex::new(DescCache {
    entries: [None; DESC_CACHE_SLOTS],
    next: 0,
});

fn desc_cache_lock() -> std::sync::MutexGuard<'static, DescCache> {
    DESC_CACHE.lock().unwrap_or_else(|e| e.into_inner())
}

fn desc_shape_matches(desc: &tr::D3D11_TEXTURE2D_DESC, r: &tr::TRITON_RESOURCE) -> bool {
    desc.Width == r.Width
        && desc.Height == r.Height
        && desc.Format == r.Format
        && (desc.SampleDesc.Count == r.SampleDesc.Count || desc.SampleDesc.Count == 1)
}

fn desc_cache_find(
    owner: usize,
    res: usize,
    r: &tr::TRITON_RESOURCE,
) -> Option<tr::D3D11_TEXTURE2D_DESC> {
    let c = desc_cache_lock();
    for e in c.entries.iter().flatten() {
        if e.owner == owner && e.res == res && desc_shape_matches(&e.desc, r) {
            return Some(e.desc);
        }
    }
    None
}

fn desc_cache_store(owner: usize, res: usize, desc: tr::D3D11_TEXTURE2D_DESC) {
    let mut c = desc_cache_lock();
    let idx = c.next % DESC_CACHE_SLOTS;
    c.next = (idx + 1) % DESC_CACHE_SLOTS;
    if let Some(slot) = c.entries.get_mut(idx) {
        *slot = Some(DescCacheEntry { owner, res, desc });
    }
}

/// Drops every cached descriptor owned by `owner` (a `TRITON_RESOURCE`
/// address); called from `blt::release_source`.
pub(crate) fn desc_cache_invalidate(owner: usize) {
    let mut c = desc_cache_lock();
    for slot in c.entries.iter_mut() {
        if slot.as_ref().is_some_and(|e| e.owner == owner) {
            *slot = None;
        }
    }
}

/// Returns the `ID3D11Texture2D` descriptor for `res` on behalf of the
/// `TRITON_RESOURCE` at `owner`, through the #9 cache when enabled.
///
/// # Safety
/// `owner` must point to a live `TRITON_RESOURCE` and `res` must be NULL or a
/// live `ID3D11Resource` pointer belonging to it.
pub(crate) unsafe fn texture2d_desc_cached(
    owner: *mut tr::TRITON_RESOURCE,
    res: *mut tr::ID3D11Resource,
) -> Option<tr::D3D11_TEXTURE2D_DESC> {
    if crate::config::config().blt_desc_cache && !owner.is_null() {
        let owner_key = owner as usize;
        let res_key = res as usize;
        // SAFETY: owner points to a live TRITON_RESOURCE (caller contract);
        // shape fields are immutable after creation.
        let r = unsafe { &*owner };
        if let Some(desc) = desc_cache_find(owner_key, res_key, r) {
            return Some(desc);
        }
        // SAFETY: res is NULL or a live resource pointer (caller contract).
        let tex = unsafe { com::texture2d_from_resource(res) }.ok()?;
        let desc = com::texture2d_desc(&tex)?;
        desc_cache_store(owner_key, res_key, desc);
        return Some(desc);
    }
    // SAFETY: res is NULL or a live resource pointer (caller contract).
    let tex = unsafe { com::texture2d_from_resource(res) }.ok()?;
    com::texture2d_desc(&tex)
}

const IID_ID3D11_FENCE: Guid = winapi::guid(
    0xaffd_e9d1,
    0x1df7,
    0x4bb7,
    [0x8a, 0x34, 0x0f, 0x46, 0x25, 0x1d, 0xab, 0x80],
);

extern "C" {
    fn tritonKmEscape(km: *const tr::TRITON_KM, esc: *mut wh::VIOGPU_ESCAPE) -> HRESULT;
}

#[derive(Clone, Copy, Default)]
struct FbJob {
    value: u64,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    slot: u32,
    queued: i64,
}

impl FbJob {
    const fn zero() -> Self {
        Self {
            value: 0,
            x0: 0,
            y0: 0,
            x1: 0,
            y1: 0,
            slot: 0,
            queued: 0,
        }
    }
}

/// SAFETY: the raw device pointers and ComPtr-owned textures are owned by the
/// driver and every access is serialized through `STATE` / `GLOCK` / `CTX_LOCK`
/// or the worker's single-threaded readback path, matching the C presenter.
unsafe impl Send for FbState {}

struct RingSlot {
    tex: Option<ComPtr<com::D3d11Texture2D>>,
    busy: bool,
}

impl RingSlot {
    const fn new() -> Self {
        Self {
            tex: None,
            busy: false,
        }
    }
}

struct FbState {
    dev: *mut tr::TRITON_DEVICE,
    staging: Option<ComPtr<com::D3d11Texture2D>>,
    width: u32,
    height: u32,
    format: tr::DXGI_FORMAT,
    need_full: bool,
    mode: PresenterMode,
    async_failed: bool,
    ring: [RingSlot; VGPU_FB_RING],
    dropped: u32,
    fence: Option<ComPtr<com::D3d11Fence>>,
    fence_value: u64,
    thread: Option<ThreadHandle>,
    jobs: [FbJob; VGPU_FB_RING],
    head: u32,
    count: u32,
    stop: bool,
    km_ptr: *mut tr::TRITON_KM,
}

impl FbState {
    const fn new() -> Self {
        Self {
            dev: core::ptr::null_mut(),
            staging: None,
            width: 0,
            height: 0,
            format: 0,
            need_full: false,
            mode: PresenterMode::Unknown,
            async_failed: false,
            ring: [RingSlot::new(), RingSlot::new(), RingSlot::new()],
            dropped: 0,
            fence: None,
            fence_value: 0,
            thread: None,
            jobs: [FbJob::zero(); VGPU_FB_RING],
            head: 0,
            count: 0,
            stop: false,
            km_ptr: core::ptr::null_mut(),
        }
    }
}

/// Process-wide presenter state (fields guarded by `STATE` like the C
/// `vgpu_fb.lock`), plus the global present lock (`GLOCK`, C `vgpu_fb_glock`)
/// and the pCtx1 Map/Unmap vs Copy/Signal serializer (`CTX_LOCK`).
static STATE: Mutex<FbState> = Mutex::new(FbState::new());
static CV_JOB: Condvar = Condvar::new();
static CV_DONE: Condvar = Condvar::new();
static GLOCK: Mutex<()> = Mutex::new(());
static CTX_LOCK: Mutex<()> = Mutex::new(());

/// Set by `DllMain(DLL_PROCESS_DETACH)` so the async worker leaves its wait
/// loop without the detach path blocking on `STATE` or joining the thread
/// under the loader lock.
static DETACH: AtomicBool = AtomicBool::new(false);

/// Best-effort worker stop from `DllMain(DLL_PROCESS_DETACH)`: `try_lock`
/// only (never blocks if another thread owns `STATE`) and never joins; the
/// worker also wakes on its 100 ms wait tick and exits on the `DETACH` flag.
///
/// Invariant: not joining here is safe because the UMD DLL can only be
/// unloaded after `vgpuFbDeviceDestroy` → `fb_reset()` has joined the worker,
/// so no worker thread is left executing in unmapped code.
pub fn process_detach() {
    DETACH.store(true, Ordering::Release);
    if let Ok(mut st) = STATE.try_lock() {
        st.stop = true;
    }
    CV_JOB.notify_all();
}

fn lock_state() -> std::sync::MutexGuard<'static, FbState> {
    match STATE.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    }
}

pub(crate) fn lock_ctx() -> std::sync::MutexGuard<'static, ()> {
    match CTX_LOCK.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    }
}

fn lock_glock() -> std::sync::MutexGuard<'static, ()> {
    match GLOCK.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    }
}

/// HKLM\SOFTWARE\vgpu FbAsync (REG_DWORD) = 0 turns the asynchronous
/// framebuffer present off. Read once per process through `crate::config`.
fn fb_async_enabled() -> bool {
    crate::config::config().fb_async
}

/// Presenter mode derived from the runtime configuration and live session state
/// so console-to-RDP transitions in the same `dwm.exe` switch to `NormalFlip`.
fn base_mode() -> PresenterMode {
    PresenterMode::from_runtime(crate::scanout::blob_scanout(), false)
}

/// Stops the worker after it drained its queue and frees everything.
fn fb_reset() {
    let thread = {
        let mut st = lock_state();
        let thread = st.thread.take();
        if thread.is_some() {
            st.stop = true;
        }
        thread
    };
    if thread.is_some() {
        CV_JOB.notify_all();
    }
    if let Some(t) = thread {
        t.join();
    }
    let mut st = lock_state();
    for slot in st.ring.iter_mut() {
        slot.tex = None; // drops ComPtr -> Release
        slot.busy = false;
    }
    st.fence = None;
    st.staging = None;
    let async_failed = st.async_failed;
    let saved = FbState::new();
    *st = saved;
    st.async_failed = async_failed;
}

unsafe fn fence_completed(fence: *mut tr::ID3D11Fence) -> u64 {
    // SAFETY: fence is a live COM fence; read its GetCompletedValue slot.
    let f = unsafe { (*(*fence).lpVtbl).GetCompletedValue };
    match f {
        // SAFETY: f is the fence's GetCompletedValue and fence is live.
        Some(f) => unsafe { f(fence) },
        None => u64::MAX,
    }
}

/// Arms `event` to be signalled when `fence` reaches `value` (#4). Returns
/// `E_FAIL` when the fence exposes no `SetEventOnCompletion` slot.
unsafe fn fence_set_event(
    fence: *mut tr::ID3D11Fence,
    value: u64,
    event: winapi::HANDLE,
) -> HRESULT {
    // SAFETY: fence is a live COM fence; read its SetEventOnCompletion slot.
    let f = unsafe { (*(*fence).lpVtbl).SetEventOnCompletion };
    match f {
        // SAFETY: f is the fence's SetEventOnCompletion and fence/event are live.
        Some(f) => unsafe { f(fence, value, event) },
        None => winapi::E_FAIL,
    }
}

unsafe fn ctx_map(
    ctx: *mut tr::ID3D11DeviceContext1,
    res: *mut tr::ID3D11Resource,
    m: *mut tr::D3D11_MAPPED_SUBRESOURCE,
) -> HRESULT {
    // SAFETY: ctx is a live ID3D11DeviceContext1; read its Map vtable slot.
    let f = unsafe { (*(*ctx).lpVtbl).Map };
    match f {
        // SAFETY: f is the context's Map and res/m are valid for the read map.
        Some(f) => unsafe { f(ctx, res, 0, winapi::D3D11_MAP_READ, 0, m) },
        None => winapi::E_FAIL,
    }
}

unsafe fn ctx_unmap(ctx: *mut tr::ID3D11DeviceContext1, res: *mut tr::ID3D11Resource) {
    // SAFETY: ctx is a live context; read its Unmap vtable slot.
    let f = unsafe { (*(*ctx).lpVtbl).Unmap };
    if let Some(f) = f {
        // SAFETY: f is the context's Unmap and res was mapped by the caller.
        unsafe { f(ctx, res, 0) };
    }
}

unsafe fn ctx_flush(ctx: *mut tr::ID3D11DeviceContext1) {
    // SAFETY: ctx is a live context; read its Flush vtable slot.
    let f = unsafe { (*(*ctx).lpVtbl).Flush };
    if let Some(f) = f {
        // SAFETY: f is the context's Flush and ctx is live.
        unsafe { f(ctx) };
    }
}

unsafe fn ctx_copy_region(
    ctx: *mut tr::ID3D11DeviceContext1,
    dst: *mut tr::ID3D11Resource,
    dx: u32,
    dy: u32,
    src: *mut tr::ID3D11Resource,
    box_: *const tr::D3D11_BOX,
) {
    // SAFETY: ctx is a live context; read its CopySubresourceRegion slot.
    let f = unsafe { (*(*ctx).lpVtbl).CopySubresourceRegion };
    if let Some(f) = f {
        // SAFETY: f is the context's CopySubresourceRegion, dst/src are live
        // resources and box_ is a valid caller box.
        unsafe { f(ctx, dst, 0, dx, dy, 0, src, 0, box_) };
    }
}

unsafe fn ctx4_signal(ctx: *mut tr::ID3D11DeviceContext4, fence: *mut tr::ID3D11Fence, value: u64) {
    // SAFETY: ctx is a live ID3D11DeviceContext4; read its Signal slot.
    let f = unsafe { (*(*ctx).lpVtbl).Signal };
    if let Some(f) = f {
        // SAFETY: f is the context's Signal and fence is a live fence.
        unsafe { f(ctx, fence, value) };
    }
}

/// Reads pixel `(x, y)` from a top-down (D3D11 default orientation) buffer with
/// `row_pitch` bytes per row and `width`x`height` pixels. Shared by every
/// mapped-file present path so full-frame and sub-rect reads use one layout.
fn top_down_pixel(
    buf: &[u8],
    row_pitch: usize,
    width: u32,
    height: u32,
    x: u32,
    y: u32,
) -> Option<u32> {
    if x >= width || y >= height || row_pitch < (width as usize).checked_mul(4)? {
        return None;
    }
    let off = (y as usize)
        .checked_mul(row_pitch)?
        .checked_add((x as usize).checked_mul(4)?)?;
    crate::simd::read_pixel(buf, off)
}

/// RAII read-only Map of a resource through `pCtx1`: `acquire` holds
/// `CTX_LOCK` only around `Map` and releases it while the mapped bytes are
/// read, and `Drop` re-acquires `CTX_LOCK` for `Unmap`, so the main thread can
/// queue the next frame while the worker reads its payload. Early returns
/// cannot leave the context mapped.
pub(crate) struct MappedTexture {
    ctx: *mut tr::ID3D11DeviceContext1,
    res: *mut tr::ID3D11Resource,
    data: *mut u8,
    row_pitch: u32,
    width: u32,
    height: u32,
}

impl MappedTexture {
    /// Maps `res` for CPU read via `ctx`; returns the raw `Map` HRESULT on
    /// failure (or `E_INVALIDARG`/`E_POINTER` for null arguments).
    ///
    /// # Safety
    /// `ctx` must be a live `ID3D11DeviceContext1` and `res` a live
    /// `ID3D11Resource` of the device; the caller must not hold `CTX_LOCK`
    /// (`acquire` takes it around `Map`).
    pub(crate) unsafe fn acquire(
        ctx: *mut tr::ID3D11DeviceContext1,
        res: *mut tr::ID3D11Resource,
        width: u32,
        height: u32,
    ) -> Result<Self, HRESULT> {
        if ctx.is_null() || res.is_null() {
            return Err(winapi::E_INVALIDARG);
        }
        // SAFETY: zero-initialises this POD C struct/stack buffer.
        let mut m: tr::D3D11_MAPPED_SUBRESOURCE = unsafe { zeroed() };
        let hr = {
            // Serialize only this Map with every other pCtx1 call.
            let _ctx = lock_ctx();
            // SAFETY: ctx is a live context, res is a live resource and _ctx
            // serializes this Map with the worker's Map/Unmap/Copy.
            unsafe { ctx_map(ctx, res, &mut m) }
        };
        if failed(hr) {
            return Err(hr);
        }
        if m.pData.is_null() {
            // SAFETY: ctx is live and res was mapped successfully above; this
            // Unmap is serialized on CTX_LOCK like every other pCtx1 call.
            unsafe {
                let _ctx = lock_ctx();
                ctx_unmap(ctx, res);
            }
            return Err(winapi::E_POINTER);
        }
        Ok(Self {
            ctx,
            res,
            data: m.pData as *mut u8,
            row_pitch: m.RowPitch,
            width,
            height,
        })
    }

    pub(crate) fn row_pitch(&self) -> u32 {
        self.row_pitch
    }

    /// Mapped bytes for the full texture (last row unpadded) at `bpp` bytes
    /// per pixel, or `None` when the pitch is narrower than a row or the span
    /// overflows.
    pub(crate) fn as_bytes_bpp(&self, bpp: usize) -> Option<&[u8]> {
        if self.height == 0 {
            return Some(&[]);
        }
        let row = (self.width as usize).checked_mul(bpp)?;
        let pitch = self.row_pitch as usize;
        if row > pitch {
            return None;
        }
        let len = (self.height as usize - 1)
            .checked_mul(pitch)?
            .checked_add(row)?;
        // SAFETY: `data` is the Map'd pointer for `height` rows of `pitch`
        // bytes and `len` spans at most that range.
        Some(unsafe { core::slice::from_raw_parts(self.data, len) })
    }

    /// Mapped bytes for the full 32-bpp texture (last row unpadded).
    pub(crate) fn as_bytes(&self) -> Option<&[u8]> {
        self.as_bytes_bpp(4)
    }

    /// Pointer to pixel `(x, y)` when inside the texture and mapped span.
    pub(crate) fn pixel_ptr(&self, x: u32, y: u32) -> Option<*mut u8> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let off = (y as usize)
            .checked_mul(self.row_pitch as usize)?
            .checked_add((x as usize).checked_mul(4)?)?;
        let len = self.as_bytes()?.len();
        if off.checked_add(4)? > len {
            return None;
        }
        // SAFETY: off is within the mapped byte range checked above.
        Some(unsafe { self.data.add(off) })
    }

    /// Reads one 32-bit pixel at `(x, y)` without alignment assumptions.
    pub(crate) fn pixel_rgba(&self, x: u32, y: u32) -> Option<u32> {
        top_down_pixel(
            self.as_bytes()?,
            self.row_pitch as usize,
            self.width,
            self.height,
            x,
            y,
        )
    }
}

impl Drop for MappedTexture {
    fn drop(&mut self) {
        // Re-acquire CTX_LOCK only for the Unmap, so the payload work between
        // Map and Unmap does not block the main thread's next present.
        let _ctx = lock_ctx();
        // SAFETY: ctx/res were live and successfully mapped in acquire; _ctx
        // serializes this Unmap with every other pCtx1 call.
        unsafe { ctx_unmap(self.ctx, self.res) };
    }
}

/// Ring textures (mapped by the worker around each readback), private fence
/// and worker thread.
unsafe fn fb_async_setup(p_d: *mut tr::TRITON_DEVICE, sd: &tr::D3D11_TEXTURE2D_DESC) -> bool {
    if lock_state().async_failed
        // SAFETY: p_d is the caller's live device; read pCtx4.
        || unsafe { (*p_d).pCtx4.is_null() }
    {
        return false;
    }
    let mut failed_setup = false;
    let mut fence: Option<ComPtr<com::D3d11Fence>> = None;
    {
        // SAFETY: p_d is the caller's live device; read pDev1.
        let dev1 = unsafe { (*p_d).pDev1 };
        // SAFETY: dev1 is a live COM device; QI returns an owning reference.
        match unsafe { com::query_interface::<com::D3d11Device5>(dev1 as *mut c_void) } {
            Err(_) => {
                failed_setup = true;
            }
            Ok(dv5) => {
                let mut raw: *mut c_void = core::ptr::null_mut();
                // SAFETY: dv5 is a live ID3D11Device5 COM object; read CreateFence.
                let create_fence = unsafe { dv5.as_vtbl().CreateFence };
                if let Some(cf) = create_fence {
                    // SAFETY: cf is the device's CreateFence; raw is a valid
                    // out-pointer and the IID is static.
                    let hr = unsafe {
                        cf(
                            dv5.raw() as *mut tr::ID3D11Device5,
                            0,
                            winapi::D3D11_FENCE_FLAG_NONE,
                            &IID_ID3D11_FENCE as *const Guid as *const tr::IID,
                            &mut raw,
                        )
                    };
                    if failed(hr) {
                        failed_setup = true;
                    } else {
                        // SAFETY: a successful CreateFence wrote one owned ref.
                        fence = unsafe { ComPtr::<com::D3d11Fence>::from_raw(raw) };
                        if fence.is_none() {
                            failed_setup = true;
                        }
                    }
                } else {
                    failed_setup = true;
                }
                // `dv5` drops here, releasing the QueryInterface reference even
                // on the failure path.
            }
        }
    }
    if !failed_setup {
        lock_state().fence = fence.take();
        for i in 0..VGPU_FB_RING {
            // SAFETY: p_d is the caller's live device; read pDev1.
            let dev = unsafe { (*p_d).pDev1 };
            // SAFETY: dev is p_d's live ID3D11Device1 and sd is a valid
            // staging ring texture descriptor.
            match unsafe { com::create_texture2d(dev, sd) } {
                Ok(tx) => {
                    let mut st = lock_state();
                    let stored = match st.ring.get_mut(i) {
                        Some(rslot) => {
                            rslot.tex = Some(tx);
                            true
                        }
                        None => false,
                    };
                    drop(st);
                    if !stored {
                        failed_setup = true;
                        break;
                    }
                }
                Err(_) => {
                    failed_setup = true;
                    break;
                }
            }
        }
    }
    if !failed_setup {
        let mut st = lock_state();
        // SAFETY: p_d is the caller's live device; take a raw pointer to its KM
        // object for the worker's escapes.
        st.km_ptr = unsafe { &mut (*p_d).Km as *mut tr::TRITON_KM };
        // SAFETY: CreateThread takes the fb_worker entry point; all Win32 args
        // are valid (null attributes/stack/tid, no thread flags).
        let raw_thread = unsafe {
            winapi::CreateThread(
                core::ptr::null_mut(),
                0,
                Some(fb_worker),
                core::ptr::null_mut(),
                0,
                core::ptr::null_mut(),
            )
        };
        let thread = if raw_thread.is_null() {
            None
        } else {
            // SAFETY: raw_thread is the new worker thread handle;
            // SetThreadPriority has no pointer preconditions.
            unsafe { winapi::SetThreadPriority(raw_thread, winapi::THREAD_PRIORITY_ABOVE_NORMAL) };
            // SAFETY: raw_thread is the non-null handle returned by CreateThread.
            unsafe { ThreadHandle::from_raw(raw_thread) }
        };
        st.thread = thread;
        if st.thread.is_some() {
            let (w, h, fmt) = (sd.Width, sd.Height, sd.Format);
            drop(st);
            tr_log!(
                "vgpu: fb presents asynchronous ({} slots, {}x{} fmt={})",
                VGPU_FB_RING,
                w,
                h,
                fmt
            );
            return true;
        }
    }
    tr_log!("vgpu: fb async setup failed; synchronous fb presents");
    {
        let mut st = lock_state();
        for slot in st.ring.iter_mut() {
            slot.tex = None; // drops ComPtr -> Release
            slot.busy = false;
        }
        st.fence = None;
        st.async_failed = true;
    }
    false
}

/// #7 coalescing decision for the unstarted tail job when all ring slots are
/// busy: a tail box inside the new box is redundant and dropped (pre-9129);
/// with `FbDirtyUnion` on, any other tail box is merged by bounding-box union
/// so its dirty pixels are preserved while reusing its slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TailMerge {
    region: PresentRegion,
    dropped: bool,
}

fn merge_queued_tail(
    current: PresentRegion,
    last: PresentRegion,
    union_enabled: bool,
) -> Option<TailMerge> {
    if last.is_empty() {
        return None;
    }
    let contained = last.x0 >= current.x0
        && last.y0 >= current.y0
        && last.x1 <= current.x1
        && last.y1 <= current.y1;
    if contained {
        Some(TailMerge {
            region: current,
            dropped: true,
        })
    } else if union_enabled {
        Some(TailMerge {
            region: current.union(last),
            dropped: false,
        })
    } else {
        None
    }
}

/// Queues the readback of the box and hands it to the worker. Takes a free
/// slot; with none free, the queued tail job is dropped when its box lies
/// inside this one, or merged by bounding-box union when `FbDirtyUnion` is on.
unsafe fn fb_async_present(
    p_d: *mut tr::TRITON_DEVICE,
    src: *mut tr::TRITON_RESOURCE,
    region: PresentRegion,
) -> bool {
    let mut region = region;
    let mut slot: usize = VGPU_FB_RING;
    {
        let mut st = lock_state();
        loop {
            if slot == VGPU_FB_RING {
                if let Some(i) = st.ring.iter().position(|s| !s.busy) {
                    slot = i;
                }
            }
            if slot == VGPU_FB_RING && st.count >= 2 {
                let last_idx = ((st.head + st.count - 1) as usize) % VGPU_FB_RING;
                let last = *st.jobs.get(last_idx).unwrap_or(&FbJob::zero());
                let last_region = PresentRegion {
                    x0: last.x0,
                    y0: last.y0,
                    x1: last.x1,
                    y1: last.y1,
                };
                if let Some(merge) = merge_queued_tail(
                    region,
                    last_region,
                    crate::config::config().fb_dirty_union,
                ) {
                    slot = last.slot as usize;
                    st.count -= 1;
                    if merge.dropped {
                        st.dropped += 1;
                    }
                    region = merge.region;
                }
            }
            if slot != VGPU_FB_RING {
                break;
            }
            let (g, res) = CV_DONE
                .wait_timeout(st, core::time::Duration::from_millis(1000))
                .unwrap_or_else(|e| e.into_inner());
            st = g;
            if res.timed_out() {
                drop(st);
                tr_log!("vgpu: fb async: no free slot after 1 s");
                return false;
            }
        }
        match st.ring.get_mut(slot) {
            Some(rslot) => rslot.busy = true,
            None => {
                drop(st);
                tr_log!("vgpu: fb async: ring slot {} out of range", slot);
                return false;
            }
        }
    }

    let (x0, y0, x1, y1) = (region.x0, region.y0, region.x1, region.y1);
    let mut job = FbJob {
        x0,
        y0,
        x1,
        y1,
        slot: slot as u32,
        ..Default::default()
    };
    // SAFETY: QueryPerformanceCounter writes through a valid stack pointer.
    unsafe { winapi::QueryPerformanceCounter(&mut job.queued) };
    let box_ = region.to_box();
    // audit U-4/L-3: serialize pCtx1 use with the worker's Map/Unmap.
    let _ctx = lock_ctx();
    let (ctx, pctx, ring_res, p4, fence) = {
        let st = lock_state();
        // SAFETY: p_d is the caller's live device; read its context/fence
        // pointers under the state lock together with the ring texture.
        unsafe {
            (
                (*p_d).pCtx1,
                (*p_d).pCtx1,
                st.ring
                    .get(slot)
                    .and_then(|rslot| rslot.tex.as_ref())
                    .map(|t| t.raw() as *mut tr::ID3D11Resource)
                    .unwrap_or(core::ptr::null_mut()),
                (*p_d).pCtx4,
                st.fence
                    .as_ref()
                    .map(|f| f.raw() as *mut tr::ID3D11Fence)
                    .unwrap_or(core::ptr::null_mut()),
            )
        }
    };
    // SAFETY: src is the caller's live resource; read its resource pointer.
    let src_res = unsafe { (*src).pResource };
    if !ring_res.is_null() {
        // SAFETY: ctx is the live context and ring_res/src_res are live
        // resources; _ctx serializes the copy with the worker's Map/Unmap.
        unsafe {
            ctx_copy_region(
                ctx,
                ring_res,
                x0 as u32,
                y0 as u32,
                src_res,
                &box_,
            );
        }
    }
    {
        let mut st = lock_state();
        st.fence_value += 1;
        job.value = st.fence_value;
    }
    if !fence.is_null() {
        // SAFETY: p4/fence are p_d's live context4/fence and job.value is the
        // new fence value that orders this copy.
        unsafe { ctx4_signal(p4, fence, job.value) };
    }
    // SAFETY: pctx is p_d's live device context.
    unsafe { ctx_flush(pctx) };
    drop(_ctx);

    {
        let mut st = lock_state();
        let idx = ((st.head + st.count) as usize) % VGPU_FB_RING;
        if let Some(job_slot) = st.jobs.get_mut(idx) {
            *job_slot = job;
        }
        st.count += 1;
        drop(st);
    }
    CV_JOB.notify_one();
    lock_state().need_full = false;
    true
}

unsafe extern "system" fn fb_worker(_arg: *mut c_void) -> u32 {
    // High-resolution waitable timer used by the polling fallback; `None` if
    // creation fails (falls back to SwitchToThread spinning exactly like the
    // previous null-handle check). `event` is the fence completion auto-reset
    // event (#4) used when FbEventWait is on; any failure falls back to the
    // timer loop for the rest of the worker's life.
    let timer = crate::os::WaitableTimer::new();
    let event = crate::os::AutoResetEvent::new();
    let mut use_event = crate::config::config().fb_event_wait && event.is_some();
    loop {
        let job: FbJob;
        {
            let mut st = lock_state();
            while st.count == 0 && !st.stop && !DETACH.load(Ordering::Acquire) {
                let (guard, _) = CV_JOB
                    .wait_timeout(st, std::time::Duration::from_millis(100))
                    .unwrap_or_else(|e| e.into_inner());
                st = guard;
            }
            if st.count == 0 || DETACH.load(Ordering::Acquire) {
                break;
            }
            job = match st.jobs.get((st.head as usize) % VGPU_FB_RING) {
                Some(j) => *j,
                None => break,
            };
        }

        // Device/fence/ring state is fixed for the worker lifetime: setup
        // creates the worker only after storing them and reset joins the
        // worker before clearing them.
        let (fence, dev_ok, width, height, format, km_ptr, ctx, ring_res) = {
            let st = lock_state();
            // SAFETY: st.dev is checked non-null; when set it is the caller's
            // live device, st.km_ptr was stored by fb_async_setup and the ring
            // texture is a live ComPtr owned by the state.
            unsafe {
                (
                    st.fence
                        .as_ref()
                        .map(|f| f.raw() as *mut tr::ID3D11Fence)
                        .unwrap_or(core::ptr::null_mut()),
                    !st.dev.is_null(),
                    st.width,
                    st.height,
                    st.format,
                    st.km_ptr,
                    if st.dev.is_null() {
                        core::ptr::null_mut()
                    } else {
                        (*st.dev).pCtx1
                    },
                    st.ring
                        .get(job.slot as usize)
                        .and_then(|s| s.tex.as_ref())
                        .map(|t| t.raw() as *mut tr::ID3D11Resource)
                        .unwrap_or(core::ptr::null_mut()),
                )
            }
        };

        // wait for the readback: yield first, then block on the fence's
        // SetEventOnCompletion event (falling back to the 200 us timer loop);
        // give up after 2 s (the frame is then copied as it is)
        // SAFETY: GetTickCount64 has no pointer preconditions.
        let deadline = unsafe { winapi::GetTickCount64() } + 2000;
        let mut spins: u32 = 0;
        loop {
            if !dev_ok || fence.is_null() {
                break;
            }
            // SAFETY: fence is the state's live COM fence; see fence_completed.
            if unsafe { fence_completed(fence) } >= job.value {
                break;
            }
            // SAFETY: GetTickCount64 has no pointer preconditions.
            let now = unsafe { winapi::GetTickCount64() };
            if now > deadline {
                static N: AtomicI32 = AtomicI32::new(0);
                if N.fetch_add(1, Ordering::SeqCst) < 3 {
                    tr_log!(
                        "vgpu: fb async: fence {} not reached after 2 s",
                        job.value
                    );
                }
                break;
            }
            if use_event {
                if spins < 8 {
                    // Short GPU copies finish while spinning; only arm the
                    // event once the fence is still pending after the yield.
                    // SAFETY: SwitchToThread has no pointer preconditions.
                    unsafe { winapi::SwitchToThread() };
                    spins += 1;
                    continue;
                }
                let ev = match event.as_ref() {
                    Some(ev) => ev,
                    None => {
                        use_event = false;
                        continue;
                    }
                };
                // SAFETY: ev is our auto-reset event handle and fence is live.
                let hr = unsafe { fence_set_event(fence, job.value, ev.as_raw()) };
                if winapi::succeeded(hr) {
                    let remain = deadline.saturating_sub(now).clamp(1, 2000) as u32;
                    // SAFETY: ev is our auto-reset event handle.
                    let w = ev.wait_ms(remain);
                    if w == winapi::WAIT_OBJECT_0 || w == winapi::WAIT_TIMEOUT {
                        // Signalled: re-check the fence (breaks next iteration).
                        // Timed out: the deadline check breaks next iteration.
                        spins += 1;
                        continue;
                    }
                    static EW: AtomicI32 = AtomicI32::new(0);
                    if EW.fetch_add(1, Ordering::SeqCst) < 3 {
                        tr_log!(
                            "vgpu: fb async: event wait failed 0x{:08x}; timer fallback",
                            w
                        );
                    }
                    use_event = false;
                    spins += 1;
                    continue;
                }
                static SE: AtomicI32 = AtomicI32::new(0);
                if SE.fetch_add(1, Ordering::SeqCst) < 3 {
                    tr_log!(
                        "vgpu: fb async: SetEventOnCompletion failed 0x{:08x}; timer fallback",
                        hr as u32
                    );
                }
                use_event = false;
                spins += 1;
                continue;
            }
            if spins < 32 || timer.is_none() {
                // SAFETY: SwitchToThread has no pointer preconditions.
                unsafe { winapi::SwitchToThread() };
            } else if let Some(ref t) = timer {
                // 200 us wait on the high-resolution timer.
                let _ = t.wait_us(200);
            }
            spins += 1;
        }
        let mut ready: i64 = 0;
        // SAFETY: QueryPerformanceCounter writes through a valid stack pointer.
        unsafe { winapi::QueryPerformanceCounter(&mut ready) };

        // audit U-4/L-3: MappedTexture::acquire holds CTX_LOCK only around Map
        // and its Drop re-acquires it around Unmap; the payload below runs
        // unlocked so fb_async_present can queue the next frame in parallel.
        // SAFETY: ctx is p_d's live context (read from STATE under lock),
        // ring_res is the job slot's live ring texture and no CTX_LOCK is held.
        let mapped = unsafe { MappedTexture::acquire(ctx, ring_res, width, height) }.ok();
        if let Some(m) = mapped {
            // the first frames' centre pixel tells a black-screen report
            // apart: app vs. copy path
            static LOGGED: AtomicI32 = AtomicI32::new(0);
            let nf = LOGGED.fetch_add(1, Ordering::SeqCst) + 1;
            if nf <= 4 {
                let c = m.pixel_rgba(width / 2, height / 2).unwrap_or(0);
                tr_log!(
                    "vgpu: fb async frame {} fence {} centre=0x{:08x}",
                    nf,
                    job.value,
                    c
                );
            }
            if crate::tearcheck::tearcheck_enabled() {
                if let Some(px) = m.pixel_ptr(job.x0 as u32, job.y0 as u32) {
                    // SAFETY: px is the top-left of the job box inside the
                    // mapped readback texture; tearcheck reads only that box.
                    unsafe {
                        crate::tearcheck::tearcheck(
                            px,
                            m.row_pitch(),
                            job.x1 - job.x0,
                            job.y1 - job.y0,
                            format,
                        );
                    }
                }
            }
            // SAFETY: zero-initialises this POD C struct/stack buffer.
            let mut esc: wh::VIOGPU_ESCAPE = unsafe { zeroed() };
            esc.Type = wh::VIOGPU_FB_PRESENT as u16;
            esc.DataLength = size_of::<wh::VIOGPU_FB_PRESENT_REQ>() as u16;
            let hr = if let Some(px) = m.pixel_ptr(job.x0 as u32, job.y0 as u32) {
                // Present request fields; px stays inside the mapped buffer.
                esc.__bindgen_anon_1.FbPresent.Pixels = px as usize as u64;
                esc.__bindgen_anon_1.FbPresent.Width = (job.x1 - job.x0) as u32;
                esc.__bindgen_anon_1.FbPresent.Height = (job.y1 - job.y0) as u32;
                esc.__bindgen_anon_1.FbPresent.Pitch = m.row_pitch();
                esc.__bindgen_anon_1.FbPresent.Format = format;
                esc.__bindgen_anon_1.FbPresent.DstX = job.x0 as u32;
                esc.__bindgen_anon_1.FbPresent.DstY = job.y0 as u32;
                esc.__bindgen_anon_1.FbPresent.FrameId = job.value as u32;
                // SAFETY: km_ptr is p_d's live KM object (stored by
                // fb_async_setup) and esc is a valid present escape request.
                unsafe { tritonKmEscape(km_ptr, &mut esc) }
            } else {
                winapi::E_FAIL
            };
            // SAFETY: reads the KMD-written NeedFull response field from the
            // escape union.
            let need_full = unsafe { esc.__bindgen_anon_1.FbPresent.NeedFull != 0 };
            if failed(hr) || need_full {
                lock_state().need_full = true;
            }
            // `m` drops here: Unmap runs before the final timestamp.
        } else {
            static MAPFAIL: AtomicI32 = AtomicI32::new(0);
            if MAPFAIL.fetch_add(1, Ordering::SeqCst) < 3 {
                tr_log!("vgpu: fb async: map slot {} failed", job.slot);
            }
            lock_state().need_full = true;
        }
        let mut done: i64 = 0;
        // SAFETY: QueryPerformanceCounter writes through a valid stack pointer.
        unsafe { winapi::QueryPerformanceCounter(&mut done) };
        let (full, dropped) = {
            let mut st = lock_state();
            if let Some(slot) = st.ring.get_mut(job.slot as usize) {
                slot.busy = false;
            }
            st.head = (st.head + 1) % (VGPU_FB_RING as u32);
            st.count = st.count.saturating_sub(1);
            let d = st.dropped;
            st.dropped = 0;
            (st.width as u64 * st.height as u64, d)
        };
        crate::stats::fb_async_stats(
            (job.x1 - job.x0) as u64 * (job.y1 - job.y0) as u64,
            full,
            job.queued,
            ready,
            done,
            dropped,
        );
        CV_DONE.notify_all();
    }
    // `timer` (an `os::WaitableTimer`) and `event` (an `os::AutoResetEvent`)
    // close their handles on drop.
    0
}

/// Called by the present path before it submits the frame's GPU work.
#[no_mangle]
pub unsafe extern "C" fn vgpuFbFrameBegin(p_d: *mut tr::TRITON_DEVICE) {
    let _g = lock_glock();
    let st = lock_state();
    let active = st.mode.is_async() && st.dev == p_d;
    let fence_value = st.fence_value;
    drop(st);
    if !active {
        return;
    }
    // SAFETY: zero-initialises this POD C struct/stack buffer.
    let mut esc: wh::VIOGPU_ESCAPE = unsafe { zeroed() };
    esc.Type = wh::VIOGPU_FB_PRESENT as u16;
    esc.DataLength = size_of::<wh::VIOGPU_FB_PRESENT_REQ>() as u16;
    // Writes the frame-id request field into the POD escape union.
    esc.__bindgen_anon_1.FbPresent.FrameId = (fence_value + 1) as u32;
    // SAFETY: p_d is the caller's live device; tritonKmEscape uses its live KM
    // object and esc is a valid request.
    unsafe { tritonKmEscape(&(*p_d).Km, &mut esc) };
}

unsafe fn fb_present_locked(
    p_d: *mut tr::TRITON_DEVICE,
    src: *mut tr::TRITON_RESOURCE,
    rects: *const Rect,
    nrects: u32,
) {
    if p_d.is_null() || src.is_null() {
        return;
    }
    // SAFETY: src and p_d were checked non-null above; read the pointers
    // needed for the present path.
    let (p_res, p_dev1, p_ctx1) = unsafe {
        ((*src).pResource, (*p_d).pDev1, (*p_d).pCtx1)
    };
    if p_res.is_null()
        || p_dev1.is_null()
        || p_ctx1.is_null()
        || base_mode() == PresenterMode::NormalFlip
    {
        return;
    }
    // SAFETY: zero-initialises this POD C struct/stack buffer.
    let mut d: tr::D3D11_TEXTURE2D_DESC = unsafe { zeroed() };
    // SAFETY: p_res is the live resource pointer read from src (checked
    // non-null above); src is the live TRITON_RESOURCE borrowed by the caller.
    if let Some(desc) = unsafe { texture2d_desc_cached(src, p_res) } {
        d = desc;
    }
    if d.SampleDesc.Count != 1 {
        return;
    }

    let same = {
        let st = lock_state();
        st.dev == p_d
            && st.width == d.Width
            && st.height == d.Height
            && st.format == d.Format
    };
    if !same {
        fb_reset();
        let mut sd = d;
        sd.MipLevels = 1;
        sd.ArraySize = 1;
        sd.Usage = winapi::D3D11_USAGE_STAGING;
        sd.BindFlags = 0;
        sd.CPUAccessFlags = winapi::D3D11_CPU_ACCESS_READ;
        sd.MiscFlags = 0;
        // SAFETY: p_dev1 is p_d's live ID3D11Device1 and sd a valid staging desc.
        let staging = match unsafe { com::create_texture2d(p_dev1, &sd) } {
            Ok(tx) => tx,
            Err(hr) => {
                tr_log!(
                    "vgpu: fb present: staging {}x{} fmt={} failed 0x{:08x}",
                    d.Width,
                    d.Height,
                    d.Format,
                    hr.raw() as u32
                );
                return;
            }
        };
        {
            let mut st = lock_state();
            st.staging = Some(staging);
            st.dev = p_d;
            st.width = d.Width;
            st.height = d.Height;
            st.format = d.Format;
            st.need_full = true;
        }
        // SAFETY: p_d is the caller's live device and sd a valid staging desc.
        let async_ok = fb_async_enabled() && unsafe { fb_async_setup(p_d, &sd) };
        lock_state().mode = if async_ok {
            PresenterMode::RdpBlt
        } else {
            PresenterMode::RdpGetFrameBuffer
        };
    }

    // bounding box of the dirty rects, clipped to the frame; whole frame when
    // unknown
    let need_full = lock_state().need_full;
    let region = if rects.is_null() || nrects == 0 || need_full {
        match PresentRegion::full(d.Width, d.Height) {
            Some(r) => r,
            None => return,
        }
    } else {
        // SAFETY: rects holds nrects caller-provided dirty rects.
        let rect_slice = unsafe { core::slice::from_raw_parts(rects, nrects as usize) };
        match PresentRegion::from_rects(rect_slice, d.Width, d.Height) {
            Some(r) => r,
            None => return,
        }
    };
    let (x0, y0, x1, y1) = (region.x0, region.y0, region.x1, region.y1);

    if lock_state().mode.is_async()
        // SAFETY: p_d/src are the caller's live device/resource and the box is
        // clipped inside the frame.
        && unsafe { fb_async_present(p_d, src, region) }
    {
        return;
    }

    let mut t = [0i64; 3];
    // SAFETY: QueryPerformanceCounter writes through a valid stack pointer.
    unsafe { winapi::QueryPerformanceCounter(&mut t[0]) };
    let box_ = region.to_box();
    let ctx = p_ctx1;
    let staging_res = {
        let st = lock_state();
        st.staging.as_ref().map(|t| t.raw() as *mut tr::ID3D11Resource)
    };
    let Some(staging_res) = staging_res else {
        return;
    };
    // P0: when the async path timed out, fb_worker may still be using pCtx1;
    // serialize the copy on CTX_LOCK exactly like the async path, then let
    // MappedTexture hold it only for Map/Unmap while the payload reads.
    {
        let _ctx = lock_ctx();
        // SAFETY: ctx is the live device context; staging_res/p_res are live
        // resources and _ctx serializes this copy with the worker's Map/Unmap.
        unsafe {
            ctx_copy_region(
                ctx,
                staging_res,
                x0 as u32,
                y0 as u32,
                p_res,
                &box_,
            );
        }
    }
    // SAFETY: ctx is the live context, staging_res is the live staging texture
    // from STATE and no CTX_LOCK is held here.
    let mapped = match unsafe { MappedTexture::acquire(ctx, staging_res, d.Width, d.Height) } {
        Ok(m) => m,
        Err(hr) => {
            tr_log!("vgpu: fb present: map failed 0x{:08x}", hr as u32);
            return;
        }
    };
    // SAFETY: QueryPerformanceCounter writes through a valid stack pointer.
    unsafe { winapi::QueryPerformanceCounter(&mut t[1]) };
    if crate::tearcheck::tearcheck_enabled() {
        if let Some(px) = mapped.pixel_ptr(x0 as u32, y0 as u32) {
            // SAFETY: px is the top-left of the dirty box inside the mapped
            // staging texture; tearcheck reads only that box.
            unsafe {
                crate::tearcheck::tearcheck(
                    px,
                    mapped.row_pitch(),
                    x1 - x0,
                    y1 - y0,
                    d.Format,
                );
            }
        }
    }
    // SAFETY: zero-initialises this POD C struct/stack buffer.
    let mut esc: wh::VIOGPU_ESCAPE = unsafe { zeroed() };
    esc.Type = wh::VIOGPU_FB_PRESENT as u16;
    esc.DataLength = size_of::<wh::VIOGPU_FB_PRESENT_REQ>() as u16;
    let hr = if let Some(px) = mapped.pixel_ptr(x0 as u32, y0 as u32) {
        // Present request fields; px is inside the mapped staging texture.
        esc.__bindgen_anon_1.FbPresent.Pixels = px as usize as u64;
        esc.__bindgen_anon_1.FbPresent.Width = (x1 - x0) as u32;
        esc.__bindgen_anon_1.FbPresent.Height = (y1 - y0) as u32;
        esc.__bindgen_anon_1.FbPresent.Pitch = mapped.row_pitch();
        esc.__bindgen_anon_1.FbPresent.Format = d.Format;
        esc.__bindgen_anon_1.FbPresent.DstX = x0 as u32;
        esc.__bindgen_anon_1.FbPresent.DstY = y0 as u32;
        // SAFETY: p_d is the caller's live device; tritonKmEscape uses its live
        // KM object and esc is a valid present request.
        unsafe { tritonKmEscape(&(*p_d).Km, &mut esc) }
    } else {
        winapi::E_FAIL
    };
    drop(mapped); // Unmap before the final timestamp, matching the old order.
    // SAFETY: QueryPerformanceCounter writes through a valid stack pointer.
    unsafe { winapi::QueryPerformanceCounter(&mut t[2]) };
    // SAFETY: reads the KMD-written NeedFull response field from the escape union.
    let need_full = unsafe { esc.__bindgen_anon_1.FbPresent.NeedFull != 0 };
    lock_state().need_full = failed(hr) || need_full;
    // SAFETY: t is a valid 3-element QPC timestamp array.
    unsafe {
        crate::stats::vgpu_fb_stats(
            region.area(),
            d.Width as u64 * d.Height as u64,
            t.as_ptr(),
        );
    }

    static FAILURES: AtomicI32 = AtomicI32::new(0);
    if failed(hr) && FAILURES.fetch_add(1, Ordering::SeqCst) < 3 {
        tr_log!(
            "vgpu: fb present escape failed 0x{:08x} ({}x{})",
            hr as u32,
            d.Width,
            d.Height
        );
    }
}

#[no_mangle]
pub unsafe extern "C" fn vgpuFbPresent(
    p_d: *mut tr::TRITON_DEVICE,
    src: *mut tr::TRITON_RESOURCE,
    rects: *const Rect,
    nrects: u32,
) {
    let _g = lock_glock();
    // SAFETY: forwards the caller's live device/resource pointers and dirty rects.
    unsafe { fb_present_locked(p_d, src, rects, nrects) };
}

/// Called from DestroyDevice before the device's state is torn down.
#[no_mangle]
pub unsafe extern "C" fn vgpuFbDeviceDestroy(p_d: *mut tr::TRITON_DEVICE) {
    let _g = lock_glock();
    // P0: drop every RETIRE entry owned by this device before DestroyDevice
    // frees TRITON_DEVICE; a failed dealloc retry must leak, never UAF later.
    // SAFETY: p_d is live until DestroyDevice returns; purge retries then drops
    // every RETIRE entry owned by this device.
    unsafe { crate::blt::purge_device(p_d) };
    // SAFETY: retires parked handles for other live devices.
    unsafe { crate::blt::retire_pending() };
    let same = lock_state().dev == p_d;
    if same {
        fb_reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presenter_mode_derives_from_runtime_switches() {
        assert_eq!(
            PresenterMode::from_runtime(true, false),
            PresenterMode::NormalFlip
        );
        assert_eq!(
            PresenterMode::from_runtime(true, true),
            PresenterMode::NormalFlip
        );
        assert_eq!(
            PresenterMode::from_runtime(false, true),
            PresenterMode::RdpBlt
        );
        assert_eq!(
            PresenterMode::from_runtime(false, false),
            PresenterMode::RdpGetFrameBuffer
        );
        assert!(PresenterMode::RdpBlt.is_async());
        assert!(!PresenterMode::RdpGetFrameBuffer.is_async());
        assert!(!PresenterMode::NormalFlip.is_async());
        assert!(!PresenterMode::Unknown.is_async());
    }

    #[test]
    fn present_region_is_top_down_and_clips_rects() {
        let full = PresentRegion::full(4, 3).unwrap();
        assert_eq!(
            full,
            PresentRegion {
                x0: 0,
                y0: 0,
                x1: 4,
                y1: 3
            }
        );
        assert_eq!(full.area(), 12);
        // sub-rect keeps top-left origin: top=1, bottom=2 maps to y0=1, y1=2
        let sub = PresentRegion::from_rects(
            &[Rect {
                left: 1,
                top: 1,
                right: 3,
                bottom: 2,
            }],
            4,
            3,
        )
        .unwrap();
        assert_eq!(sub, PresentRegion { x0: 1, y0: 1, x1: 3, y1: 2 });
        assert_eq!(sub.area(), 2);
        // multi-rect union clipped to the frame
        let union = PresentRegion::from_rects(
            &[
                Rect { left: -2, top: -1, right: 2, bottom: 2 },
                Rect { left: 3, top: 1, right: 9, bottom: 9 },
            ],
            4,
            3,
        )
        .unwrap();
        assert_eq!(union, PresentRegion { x0: 0, y0: 0, x1: 4, y1: 3 });
        // empty / inverted / out-of-frame rects are rejected
        assert!(PresentRegion::full(0, 3).is_none());
        assert!(PresentRegion::from_rects(&[], 4, 3).is_none());
        assert!(PresentRegion::from_rects(
            &[Rect { left: 3, top: 0, right: 1, bottom: 2 }],
            4,
            3
        )
        .is_none());
        assert!(PresentRegion::from_rects(
            &[Rect { left: 10, top: 0, right: 12, bottom: 2 }],
            4,
            3
        )
        .is_none());
    }

    #[test]
    fn present_region_union_and_tail_merge() {
        let a = PresentRegion { x0: 1, y0: 2, x1: 4, y1: 6 };
        let b = PresentRegion { x0: 3, y0: 0, x1: 8, y1: 3 };
        assert_eq!(a.union(b), PresentRegion { x0: 1, y0: 0, x1: 8, y1: 6 });
        assert!(!a.is_empty());
        assert!(PresentRegion { x0: 2, y0: 0, x1: 2, y1: 9 }.is_empty());

        let cur = PresentRegion { x0: 10, y0: 10, x1: 20, y1: 20 };
        let inside = PresentRegion { x0: 12, y0: 12, x1: 18, y1: 18 };
        let overlap = PresentRegion { x0: 15, y0: 15, x1: 30, y1: 25 };
        let disjoint = PresentRegion { x0: 0, y0: 0, x1: 5, y1: 5 };
        // A contained tail is redundant (dropped) in both modes.
        let m = merge_queued_tail(cur, inside, false).unwrap();
        assert_eq!(m.region, cur);
        assert!(m.dropped);
        // Off: overlapping tail is not merged (the pre-9129 wait path).
        assert!(merge_queued_tail(cur, overlap, false).is_none());
        assert!(merge_queued_tail(cur, disjoint, false).is_none());
        // On: union bounding box, no pixels dropped.
        let m = merge_queued_tail(cur, overlap, true).unwrap();
        assert_eq!(m.region, PresentRegion { x0: 10, y0: 10, x1: 30, y1: 25 });
        assert!(!m.dropped);
        let m = merge_queued_tail(cur, disjoint, true).unwrap();
        assert_eq!(m.region, PresentRegion { x0: 0, y0: 0, x1: 20, y1: 20 });
        assert!(!m.dropped);
        // Empty tail boxes are ignored.
        assert!(merge_queued_tail(cur, PresentRegion { x0: 0, y0: 0, x1: 0, y1: 0 }, true).is_none());
    }

    #[test]
    fn present_region_to_box_matches_d3d11_convention() {
        let b = PresentRegion { x0: 1, y0: 2, x1: 3, y1: 4 }.to_box();
        assert_eq!((b.left, b.top, b.front), (1, 2, 0));
        assert_eq!((b.right, b.bottom, b.back), (3, 4, 1));
    }

    #[test]
    fn orientation_helper_reads_top_down_synthetic_buffer() {
        // 2x2 pixels, pitch 12 (4 bytes padding per row): row-major top-down
        let mut buf = vec![0u8; 2 * 12];
        let p0 = u32::from_ne_bytes([0x11, 0x22, 0x33, 0x44]);
        let p1 = u32::from_ne_bytes([0x55, 0x66, 0x77, 0x88]);
        let p2 = u32::from_ne_bytes([0x99, 0xaa, 0xbb, 0xcc]);
        let p3 = u32::from_ne_bytes([0xdd, 0xee, 0x01, 0x02]);
        buf[0..4].copy_from_slice(&p0.to_ne_bytes());
        buf[4..8].copy_from_slice(&p1.to_ne_bytes());
        buf[12..16].copy_from_slice(&p2.to_ne_bytes());
        buf[16..20].copy_from_slice(&p3.to_ne_bytes());
        assert_eq!(top_down_pixel(&buf, 12, 2, 2, 0, 0), Some(p0));
        assert_eq!(top_down_pixel(&buf, 12, 2, 2, 1, 0), Some(p1));
        assert_eq!(top_down_pixel(&buf, 12, 2, 2, 0, 1), Some(p2));
        assert_eq!(top_down_pixel(&buf, 12, 2, 2, 1, 1), Some(p3));
        // padding bytes and out-of-range coordinates are not readable
        assert_eq!(top_down_pixel(&buf, 12, 2, 2, 2, 0), None);
        assert_eq!(top_down_pixel(&buf, 12, 2, 2, 0, 2), None);
        assert_eq!(top_down_pixel(&buf, 4, 2, 2, 0, 0), None);
    }

    #[test]
    fn desc_cache_round_trip_shape_check_and_invalidate() {
        let owner = 0xDEAD_0001usize;
        let res = 0xDEAD_0002usize;
        let other = 0xDEAD_0101usize;
        desc_cache_invalidate(owner);
        desc_cache_invalidate(other);

        // SAFETY: zero-initialises test POD structs; fields are then set.
        let mut r: tr::TRITON_RESOURCE = unsafe { zeroed() };
        r.Width = 1920;
        r.Height = 1080;
        r.Format = 87;
        r.SampleDesc.Count = 1;
        // SAFETY: zero-initialises a test descriptor; fields are then set.
        let mut desc: tr::D3D11_TEXTURE2D_DESC = unsafe { zeroed() };
        desc.Width = 1920;
        desc.Height = 1080;
        desc.Format = 87;
        desc.SampleDesc.Count = 1;
        desc.MipLevels = 1;

        desc_cache_store(owner, res, desc);
        let got = desc_cache_find(owner, res, &r).expect("stored descriptor must hit");
        assert_eq!(got.Width, 1920);
        assert_eq!(got.Height, 1080);
        assert_eq!(got.Format, 87);
        assert_eq!(got.MipLevels, 1);

        // A different resource pointer must not reuse the entry.
        assert!(desc_cache_find(owner, res + 1, &r).is_none());
        // A stale shape (swapchain resize) is rejected even if the slot survives.
        r.Width = 1280;
        assert!(desc_cache_find(owner, res, &r).is_none());
        r.Width = 1920;

        // A companion texture is single-sample even when the back buffer is not.
        r.SampleDesc.Count = 2;
        assert!(desc_cache_find(owner, res, &r).is_some());
        r.SampleDesc.Count = 1;

        // Invalidation removes only the owning resource's entries.
        desc_cache_store(other, res, desc);
        desc_cache_store(owner, res, desc);
        desc_cache_invalidate(owner);
        assert!(desc_cache_find(owner, res, &r).is_none());
        assert!(desc_cache_find(other, res, &r).is_some());
        desc_cache_invalidate(other);
        assert!(desc_cache_find(other, res, &r).is_none());
    }
}
