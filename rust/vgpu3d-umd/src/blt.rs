//! Blt-model windowed presents: coherent virgl 3D source staging, readback
//! copy, RGBA->BGRA swizzle, pipelining gates and deferred deallocation.
//!
//! Port of `vgpuBltSource`, `vgpuBltSourceRelease`, `vgpuBltDeallocDeferred`,
//! `vgpuBltRetirePending`, `vgpu_blt_coherent_alloc`, `vgpu_blt_pipeline`,
//! `vgpu_blt_early_flush`, `vgpu_blt_persistent_map`, `vgpu_blt_lock_slot`,
//! `vgpu_blt_unlock_slot` and `vgpu_is_rgba8`/`vgpu_is_bgra8` from
//! `vgpu_triton_backend.c`.

use core::ffi::c_void;
use core::mem::{size_of, zeroed};
use core::sync::atomic::{AtomicI32, Ordering};
use std::sync::Mutex;

use vgpu3d_abi::triton as tr;
use vgpu3d_abi::wddm_hw as wh;

use crate::com::ComPtr;
use crate::fb::MappedTexture;
use crate::pixel_format::PixelFormat;
use crate::tr_log;
use crate::winapi::{self, failed, succeeded, HANDLE, HRESULT};

const VGPU_BLT_SOURCE_RING: usize = 3;
const VGPU_BLT_STAGING_RING: usize = 3;

const VIRGL_FORMAT_B8G8R8X8_UNORM: u32 = 2;

extern "C" {
    fn tritonKmRequestResidency(km: *mut tr::TRITON_KM, h_allocation: tr::D3DKMT_HANDLE) -> HRESULT;
    fn tritonKmWaitPaging(km: *mut tr::TRITON_KM, hr: HRESULT, value: u64) -> HRESULT;
}

/// Cap on parked `pfnDeallocateCb` retries; past this a handle is leaked.
const RETIRE_CAP: usize = 512;

/// Pending `pfnDeallocateCb` retries: (device pointer as usize, handle).
struct RetireQueue {
    entries: Vec<(usize, tr::D3DKMT_HANDLE)>,
}

impl RetireQueue {
    const fn new() -> Self {
        Self { entries: Vec::new() }
    }

    /// Park `(dev, h)` unless the queue is full; returns false when full.
    fn push(&mut self, dev: usize, h: tr::D3DKMT_HANDLE) -> bool {
        if self.entries.len() >= RETIRE_CAP {
            return false;
        }
        self.entries.push((dev, h));
        true
    }

    /// Remove and return every entry belonging to `dev`, preserving order.
    fn take_for_device(&mut self, dev: usize) -> Vec<(usize, tr::D3DKMT_HANDLE)> {
        let mut mine = Vec::new();
        self.entries.retain(|&(p, h)| {
            if p == dev {
                mine.push((p, h));
                false
            } else {
                true
            }
        });
        mine
    }

    /// Remove and return every pending entry.
    fn take_all(&mut self) -> Vec<(usize, tr::D3DKMT_HANDLE)> {
        core::mem::take(&mut self.entries)
    }
}

static RETIRE: Mutex<RetireQueue> = Mutex::new(RetireQueue::new());

/// Serializes every `dealloc_once`/`RETIRE` sequence against device teardown:
/// `retire_pending` and `purge_device` both hold this guard across their
/// `dealloc_once` calls and `RETIRE` mutations, so `purge_device(p_d)` cannot
/// return while an in-flight `dealloc_once(p_d, _)` is still running and a
/// `retire_pending` cannot re-push a freed `(p_d, h)` after the purge.
/// Lock order: `RETIRE_DRAIN` → `RETIRE`.
static RETIRE_DRAIN: Mutex<()> = Mutex::new(());

fn drain_lock() -> std::sync::MutexGuard<'static, ()> {
    match RETIRE_DRAIN.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    }
}

fn inc_guarded(counter: &AtomicI32, limit: i32) -> bool {
    counter.fetch_add(1, Ordering::SeqCst) < limit
}

unsafe fn dealloc_once(p_d: *mut tr::TRITON_DEVICE, h: tr::D3DKMT_HANDLE) -> bool {
    if p_d.is_null() || h == 0 {
        return false;
    }
    // SAFETY: p_d is non-null and the caller guarantees a live TRITON_DEVICE.
    let (f, h_rt) = unsafe {
        (
            (*p_d).KTCallbacks.pfnDeallocateCb,
            (*p_d).hRTDevice.handle,
        )
    };
    let Some(f) = f else {
        return false;
    };
    // SAFETY: zero-initialises this POD C struct/stack buffer.
    let mut da: tr::D3DDDICB_DEALLOCATE = unsafe { zeroed() };
    da.NumAllocations = 1;
    da.HandleList = &h as *const tr::D3DKMT_HANDLE;
    // SAFETY: f is the runtime's pfnDeallocateCb and da is a valid
    // single-allocation deallocate request.
    let hr = unsafe { f(h_rt, &da) };
    if failed(hr) {
        static LOGGED: AtomicI32 = AtomicI32::new(0);
        if inc_guarded(&LOGGED, 6) {
            tr_log!(
                "vgpu: blt source: dealloc 0x{:x} failed 0x{:08x} (present pending?), deferring",
                h,
                hr as u32
            );
        }
        return false;
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn vgpuBltRetirePending() {
    // SAFETY: retires parked handles; all queued devices are live at this point.
    unsafe { retire_pending() };
}

pub(crate) unsafe fn retire_pending() {
    let _drain = drain_lock();
    let pending = {
        let mut q = RETIRE.lock().unwrap_or_else(|e| e.into_inner());
        q.take_all()
    };
    let mut kept: Vec<(usize, tr::D3DKMT_HANDLE)> = Vec::with_capacity(pending.len());
    for &(p, h) in pending.iter() {
        // SAFETY: the entry was queued with a device pointer that stays alive
        // until vgpuFbDeviceDestroy purges its entries; RETIRE_DRAIN is held
        // so teardown waits for this dealloc before freeing p.
        let ok = unsafe { dealloc_once(p as *mut tr::TRITON_DEVICE, h) };
        if !ok {
            kept.push((p, h));
        }
    }
    if !kept.is_empty() {
        let mut q = RETIRE.lock().unwrap_or_else(|e| e.into_inner());
        for (p, h) in kept {
            let _ = q.push(p, h);
        }
    }
}

/// Maximum cached single-sample MSAA resolve textures across active devices.
const RESOLVE_CACHE_CAP: usize = 4;

struct ResolveEntry {
    dev: usize,
    width: u32,
    height: u32,
    format: tr::DXGI_FORMAT,
    tex: usize, // *mut tr::ID3D11Texture2D
}

struct ResolveCache {
    entries: Vec<ResolveEntry>,
}

impl ResolveCache {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn find(
        &self,
        dev: usize,
        width: u32,
        height: u32,
        format: tr::DXGI_FORMAT,
    ) -> Option<usize> {
        self.entries
            .iter()
            .find(|e| e.dev == dev && e.width == width && e.height == height && e.format == format)
            .map(|e| e.tex)
    }

    fn push_with_cap(&mut self, entry: ResolveEntry, cap: usize) -> Option<ResolveEntry> {
        let evicted = if self.entries.len() >= cap {
            Some(self.entries.remove(0))
        } else {
            None
        };
        self.entries.push(entry);
        evicted
    }

    fn drain_device(&mut self, dev: usize) -> Vec<ResolveEntry> {
        let mut dropped = Vec::new();
        let mut kept = Vec::with_capacity(self.entries.len());
        for e in self.entries.drain(..) {
            if e.dev == dev {
                dropped.push(e);
            } else {
                kept.push(e);
            }
        }
        self.entries = kept;
        dropped
    }
}

static RESOLVE_CACHE: Mutex<ResolveCache> = Mutex::new(ResolveCache::new());

/// Concrete DXGI format passed to `ID3D11DeviceContext::ResolveSubresource`
/// (resolving a `TYPELESS` texture requires a concrete typed format).
fn msaa_resolve_format(f: tr::DXGI_FORMAT) -> tr::DXGI_FORMAT {
    match f {
        winapi::DXGI_FORMAT_R8G8B8A8_TYPELESS => winapi::DXGI_FORMAT_R8G8B8A8_UNORM,
        winapi::DXGI_FORMAT_B8G8R8A8_TYPELESS => winapi::DXGI_FORMAT_B8G8R8A8_UNORM,
        winapi::DXGI_FORMAT_B8G8R8X8_TYPELESS => winapi::DXGI_FORMAT_B8G8R8X8_UNORM,
        winapi::DXGI_FORMAT_R10G10B10A2_TYPELESS => winapi::DXGI_FORMAT_R10G10B10A2_UNORM,
        winapi::DXGI_FORMAT_R16G16B16A16_TYPELESS => winapi::DXGI_FORMAT_R16G16B16A16_FLOAT,
        other => other,
    }
}

fn release_resolve_entries(entries: Vec<ResolveEntry>) {
    for entry in entries {
        // SAFETY: each cached `tex` is an owning COM ID3D11Texture2D pointer
        // returned by `create_texture2d(...).into_raw()`.
        let ptr =
            unsafe { ComPtr::<crate::com::D3d11Texture2D>::from_raw(entry.tex as *mut c_void) };
        drop(ptr);
    }
}

fn purge_resolve_from(cache_mutex: &Mutex<ResolveCache>, dev: usize) {
    let dropped = {
        let mut cache = cache_mutex.lock().unwrap_or_else(|e| e.into_inner());
        cache.drain_device(dev)
    };
    release_resolve_entries(dropped);
}

fn purge_resolve_for_device(dev: usize) {
    purge_resolve_from(&RESOLVE_CACHE, dev);
}

fn cache_insert_or_reuse(
    cache_mutex: &Mutex<ResolveCache>,
    dev: usize,
    width: u32,
    height: u32,
    format: tr::DXGI_FORMAT,
    tx: ComPtr<crate::com::D3d11Texture2D>,
) -> Option<ComPtr<crate::com::D3d11Texture2D>> {
    let mut evicted = None;
    let mut redundant = None;
    let returned = {
        let mut cache = cache_mutex.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = cache.find(dev, width, height, format) {
            // Another thread raced ahead and populated the slot; AddRef it and
            // drop our redundant allocation after releasing the lock.
            redundant = Some(tx);
            // SAFETY: cache lock keeps `existing` alive while we AddRef it.
            unsafe {
                ComPtr::<crate::com::D3d11Texture2D>::add_ref_from_raw(existing as *mut c_void)
            }
        } else {
            let raw = tx.raw();
            // SAFETY: `tx` is alive and we hold the cache lock; AddRef one
            // reference for the cache entry and return `tx` to the caller.
            let cache_owner =
                unsafe { ComPtr::<crate::com::D3d11Texture2D>::add_ref_from_raw(raw) };
            let Some(cache_owner) = cache_owner else {
                return Some(tx);
            };
            evicted = cache.push_with_cap(
                ResolveEntry {
                    dev,
                    width,
                    height,
                    format,
                    tex: cache_owner.into_raw() as usize,
                },
                RESOLVE_CACHE_CAP,
            );
            Some(tx)
        }
    };
    drop(redundant);
    if let Some(entry) = evicted {
        release_resolve_entries(vec![entry]);
    }
    returned
}

unsafe fn acquire_resolve_texture(
    p_d: *mut tr::TRITON_DEVICE,
    p_dev1: *mut tr::ID3D11Device1,
    width: u32,
    height: u32,
    format: tr::DXGI_FORMAT,
) -> Option<ComPtr<crate::com::D3d11Texture2D>> {
    let dev = p_d as usize;
    {
        let cache = RESOLVE_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = cache.find(dev, width, height, format) {
            // SAFETY: cache lock keeps `existing` alive while we AddRef it.
            return unsafe {
                ComPtr::<crate::com::D3d11Texture2D>::add_ref_from_raw(existing as *mut c_void)
            };
        }
    }
    // SAFETY: zero-initialises a POD D3D11_TEXTURE2D_DESC.
    let mut rd: tr::D3D11_TEXTURE2D_DESC = unsafe { zeroed() };
    rd.Width = width;
    rd.Height = height;
    rd.MipLevels = 1;
    rd.ArraySize = 1;
    rd.Format = format;
    rd.SampleDesc.Count = 1;
    rd.SampleDesc.Quality = 0;
    rd.Usage = winapi::D3D11_USAGE_DEFAULT;
    rd.BindFlags = 0;
    rd.CPUAccessFlags = 0;
    rd.MiscFlags = 0;
    // SAFETY: p_dev1 is the live ID3D11Device1 and rd describes a valid 1x texture.
    let Ok(tx) = (unsafe { crate::com::create_texture2d(p_dev1, &rd) }) else {
        return None;
    };
    cache_insert_or_reuse(&RESOLVE_CACHE, dev, width, height, format, tx)
}

/// Called from `vgpuFbDeviceDestroy(p_d)` before `DestroyDevice` frees the
/// device: retry each pending dealloc for `p_d` a bounded number of times,
/// then unconditionally drop every entry for `p_d`. Leaking a KMT handle at
/// device teardown is far safer than a later `retire_pending` dereferencing
/// the freed `TRITON_DEVICE`.
pub(crate) unsafe fn purge_device(p_d: *mut tr::TRITON_DEVICE) {
    if p_d.is_null() {
        return;
    }
    purge_resolve_for_device(p_d as usize);
    let _drain = drain_lock();
    let dev = p_d as usize;
    let mine = {
        let mut q = RETIRE.lock().unwrap_or_else(|e| e.into_inner());
        q.take_for_device(dev)
    };
    for &(_, h) in mine.iter() {
        if h == 0 {
            continue;
        }
        for _ in 0..3 {
            // SAFETY: `p_d` is still live in vgpuFbDeviceDestroy, RETIRE_DRAIN
            // keeps retire_pending from touching its entries and the result is
            // dropped either way.
            if unsafe { dealloc_once(p_d, h) } {
                break;
            }
            // SAFETY: Win32 Sleep has no pointer preconditions.
            unsafe { winapi::Sleep(1) };
        }
    }
}

unsafe fn dealloc_deferred(p_d: *mut tr::TRITON_DEVICE, h: tr::D3DKMT_HANDLE) {
    if h == 0 {
        return;
    }
    // SAFETY: p_d is the caller's live device and h is its allocation handle.
    if unsafe { dealloc_once(p_d, h) } {
        return;
    }
    // a queued blt present retires at DWM's next frame boundary; give it a
    // few milliseconds before parking the handle
    for _ in 0..8 {
        // SAFETY: Win32 Sleep has no pointer preconditions.
        unsafe { winapi::Sleep(2) };
        // SAFETY: p_d is the caller's live device and h is its allocation handle.
        if unsafe { dealloc_once(p_d, h) } {
            return;
        }
    }
    let _drain = drain_lock();
    let mut q = RETIRE.lock().unwrap_or_else(|e| e.into_inner());
    if !q.push(p_d as usize, h) {
        static FULL: AtomicI32 = AtomicI32::new(0);
        if inc_guarded(&FULL, 3) {
            tr_log!("vgpu: blt retire list full; handle 0x{:x} leaked", h);
        }
    }
}

/// Result of a single `pfnLockCb` call, before deciding how to own it.
struct RawLock {
    hr: HRESULT,
    data: *mut c_void,
    unlock: tr::PFND3DDDI_UNLOCKCB,
    h_rt: HANDLE,
}

/// Builds and issues a write-only KMD lock for `h`; the caller owns the
/// returned mapping until `pfnUnlockCb` is called (see `LockedSlot`).
///
/// # Safety
/// `p_d` must be `NULL` or point to a live `TRITON_DEVICE`; `h` must be an
/// allocation handle belonging to that device (0 is rejected).
unsafe fn lock_allocation(p_d: *mut tr::TRITON_DEVICE, h: tr::D3DKMT_HANDLE) -> RawLock {
    if p_d.is_null() || h == 0 {
        return RawLock {
            hr: winapi::E_INVALIDARG,
            data: core::ptr::null_mut(),
            unlock: None,
            h_rt: core::ptr::null_mut(),
        };
    }
    // SAFETY: p_d is non-null and the caller guarantees a live TRITON_DEVICE.
    let (lock_cb, unlock_cb, h_rt) = unsafe {
        (
            (*p_d).KTCallbacks.pfnLockCb,
            (*p_d).KTCallbacks.pfnUnlockCb,
            (*p_d).hRTDevice.handle,
        )
    };
    let Some(lock_cb) = lock_cb else {
        return RawLock {
            hr: winapi::E_FAIL,
            data: core::ptr::null_mut(),
            unlock: unlock_cb,
            h_rt,
        };
    };
    // SAFETY: zero-initialises this POD C struct/stack buffer.
    let mut lock: tr::D3DDDICB_LOCK = unsafe { zeroed() };
    lock.hAllocation = h;
    // SAFETY: Fills a zeroed ioctl union flag bitfield; POD write into the local request.
    unsafe {
        lock.Flags
            .__bindgen_anon_1
            .__bindgen_anon_1
            .set_WriteOnly(1);
    }
    // SAFETY: lock_cb is pfnLockCb and lock is a valid allocation-lock request.
    let hr = unsafe { lock_cb(h_rt, &mut lock) };
    RawLock {
        hr,
        data: lock.pData,
        unlock: unlock_cb,
        h_rt,
    }
}

/// Builds the single-allocation unlock request for `h`.
fn unlock_request(h: &tr::D3DKMT_HANDLE) -> tr::D3DDDICB_UNLOCK {
    // SAFETY: zero-initialises this POD C struct/stack buffer.
    let mut unlock: tr::D3DDDICB_UNLOCK = unsafe { zeroed() };
    unlock.NumAllocations = 1;
    unlock.phAllocations = h as *const tr::D3DKMT_HANDLE;
    unlock
}

/// RAII lock of one coherent allocation: `Drop` calls `pfnUnlockCb` exactly
/// once, so early returns cannot leave the slot locked.
struct LockedSlot {
    unlock: tr::PFND3DDDI_UNLOCKCB,
    h_rt: HANDLE,
    h: tr::D3DKMT_HANDLE,
    data: *mut c_void,
}

impl LockedSlot {
    /// Locks `h`; returns the raw HRESULT alongside `None` when the runtime
    /// refused the lock or returned a null mapping, so the caller can log the
    /// same diagnostic as before.
    ///
    /// # Safety
    /// `p_d` must be `NULL` or point to a live `TRITON_DEVICE` that owns
    /// allocation handle `h`.
    unsafe fn acquire(
        p_d: *mut tr::TRITON_DEVICE,
        h: tr::D3DKMT_HANDLE,
    ) -> (HRESULT, Option<Self>) {
        // SAFETY: p_d is the caller's live device and h is its allocation handle.
        let raw = unsafe { lock_allocation(p_d, h) };
        if failed(raw.hr) || raw.data.is_null() {
            (raw.hr, None)
        } else {
            (
                raw.hr,
                Some(Self {
                    unlock: raw.unlock,
                    h_rt: raw.h_rt,
                    h,
                    data: raw.data,
                }),
            )
        }
    }

    fn data(&self) -> *mut c_void {
        self.data
    }
}

impl Drop for LockedSlot {
    fn drop(&mut self) {
        if let Some(unlock) = self.unlock {
            let req = unlock_request(&self.h);
            // SAFETY: unlock is the device's pfnUnlockCb, h_rt its RT device
            // handle and req names the handle locked in `acquire`.
            unsafe { unlock(self.h_rt, &req) };
        }
    }
}

/// # Safety
/// `p_d` must be `NULL` or point to a live `TRITON_DEVICE`; `h` must be its
/// allocation handle (0 is rejected).
unsafe fn unlock_slot(p_d: *mut tr::TRITON_DEVICE, h: tr::D3DKMT_HANDLE) {
    if p_d.is_null() || h == 0 {
        return;
    }
    // SAFETY: p_d is non-null and the caller guarantees a live TRITON_DEVICE.
    let (f, h_rt) = unsafe {
        (
            (*p_d).KTCallbacks.pfnUnlockCb,
            (*p_d).hRTDevice.handle,
        )
    };
    let Some(f) = f else {
        return;
    };
    let unlock = unlock_request(&h);
    // SAFETY: f is pfnUnlockCb and unlock is a valid single-allocation request.
    unsafe { f(h_rt, &unlock) };
}

/// # Safety
/// `p_d` must be `NULL` or point to a live `TRITON_DEVICE`; `h` must be its
/// allocation handle (0 is rejected).
unsafe fn lock_slot(p_d: *mut tr::TRITON_DEVICE, h: tr::D3DKMT_HANDLE) -> *mut c_void {
    // SAFETY: p_d is the caller's live device and h is its allocation handle.
    let raw = unsafe { lock_allocation(p_d, h) };
    if failed(raw.hr) || raw.data.is_null() {
        static N: AtomicI32 = AtomicI32::new(0);
        if inc_guarded(&N, 5) {
            tr_log!(
                "vgpu: blt source: persistent Lock(0x{:x}) failed 0x{:08x}",
                h,
                raw.hr as u32
            );
        }
        return core::ptr::null_mut();
    }
    raw.data
}

/// Pipelined synchronous blt presents: on unless `HKLM\SOFTWARE\vgpu
/// BltPipeline` (REG_DWORD) = 0. Value 1 ships the frame written one present
/// ago, 2 (default) ships the frame written two presents ago (the 3-slot
/// staging ring); 0 disables pipelining. Loaded once through `crate::config`.
fn blt_pipeline() -> u32 {
    crate::config::config().blt_pipeline
}

/// P1: submit the frame's D3D11 batch before the blocking Map in
/// `vgpuBltSource`. On unless `HKLM\SOFTWARE\vgpu BltEarlyFlush` = 0.
fn blt_early_flush() -> bool {
    crate::config::config().blt_early_flush
}

/// `BltHysteresis` (default off): decays the fast-frame run on a slow frame
/// instead of hard-resetting it.  Off is the pre-9128 conservative gate
/// (warmup 8, reset to zero on any slow frame, unconditional early flush);
/// on keeps the decay fallback but still requires this present to be fast,
/// so a settling frame is never pipelined.
fn blt_hysteresis() -> bool {
    crate::config::config().blt_hysteresis
}

/// #5 blt pipelining hysteresis: decay the fast-frame run by this much on a
/// single slow frame instead of resetting to zero.
const BLT_FAST_DECAY: u32 = 2;
/// Frames less than 50 ms apart (QPF/20) count as a fast run.
const BLT_FAST_DIV: i64 = 20;
/// An idle gap over 250 ms (QPF/4) hard-resets the fast run.
const BLT_IDLE_RESET_DIV: i64 = 4;
/// Warmup frames before pipelining: 8 in both modes.  The 3-frame warmup
/// let a short taskbar/XAML relayout burst ship its penultimate frame (9089
/// glyph corruption regression), so it is not lowered again.
const BLT_FAST_WARMUP: u32 = 8;

/// Next fast-frame run counter for a present at `now_qpc` following
/// `last_qpc`. With hysteresis, one slow frame decays the run by
/// `BLT_FAST_DECAY` and only an idle gap over 250 ms resets it; without, any
/// slow frame resets it to zero (pre-9128).
fn next_blt_fast_run(
    fast_run: u32,
    last_qpc: i64,
    now_qpc: i64,
    qpf: i64,
    hysteresis: bool,
) -> u32 {
    if last_qpc == 0 {
        return 0;
    }
    let gap = now_qpc.saturating_sub(last_qpc);
    let fast = gap < qpf / BLT_FAST_DIV;
    if fast {
        return (fast_run + 1).min(1000);
    }
    if !hysteresis {
        return 0;
    }
    if gap > qpf / BLT_IDLE_RESET_DIV {
        0
    } else {
        fast_run.saturating_sub(BLT_FAST_DECAY)
    }
}

/// Warmup frames required before the pipeline ships an older frame.
fn blt_fast_warmup(hysteresis: bool) -> u32 {
    let _ = hysteresis;
    BLT_FAST_WARMUP
}

/// Whether this present ships the earlier pipeline frame: pipeline depth and
/// staging ring primed, the fast run past the warmup, and *this* present fast.
/// A slow/settling present must always read back its own staging slot.
fn blt_pipelined(eff_depth: u32, blt_frames: u32, fast_run: u32, fast_now: bool, hysteresis: bool) -> bool {
    fast_now && eff_depth >= 1 && blt_frames >= eff_depth && fast_run >= blt_fast_warmup(hysteresis)
}

/// Early flush (P1) decision: with hysteresis it only runs while the pipeline
/// is active (an unpipelined present is about to wait for its own copy
/// anyway); without, it stays unconditional (pre-9128).
fn blt_should_early_flush(pipelined: bool, early_flush: bool, hysteresis: bool) -> bool {
    early_flush && (pipelined || !hysteresis)
}

/// P2: keep the blt-source ring slots mapped for the resource lifetime
/// instead of pfnLockCb/pfnUnlockCb every present. On unless
/// `HKLM\SOFTWARE\vgpu BltPersistentMap` = 0.
fn blt_persistent_map() -> bool {
    crate::config::config().blt_persistent_map
}

/// #6 dirty-rect partial blts: frame-age ring depth and full-frame fallback
/// threshold (percent of the frame area).
const BLT_DIRTY_AGE: usize = 3;
const BLT_DIRTY_MAX_PCT: u64 = 60;

/// Reads box `idx` (x0,y0,x1,y1) from a flat 4*age LONG array; empty/invalid
/// boxes are `None`.
fn box_at(storage: &[i32], idx: usize) -> Option<crate::fb::PresentRegion> {
    let base = idx.checked_mul(4)?;
    let x0 = *storage.get(base)?;
    let y0 = *storage.get(base + 1)?;
    let x1 = *storage.get(base + 2)?;
    let y1 = *storage.get(base + 3)?;
    if x1 <= x0 || y1 <= y0 {
        None
    } else {
        Some(crate::fb::PresentRegion { x0, y0, x1, y1 })
    }
}

/// Stores `region` into box `idx` of a flat 4*age LONG array.
fn store_box(storage: &mut [i32], idx: usize, region: crate::fb::PresentRegion) {
    let Some(base) = idx.checked_mul(4) else {
        return;
    };
    let vals = [region.x0, region.y0, region.x1, region.y1];
    for (k, v) in vals.iter().enumerate() {
        if let Some(slot) = storage.get_mut(base + k) {
            *slot = *v;
        }
    }
}

/// Resets all dirty-rect and staging-box tracking on `src`.
fn reset_dirty_history(src: &mut tr::TRITON_RESOURCE) {
    src.vgpuDirtyValid = 0;
    src.vgpuDirtyW = 0;
    src.vgpuDirtyH = 0;
    src.vgpuDirtyBox.fill(0);
    src.vgpuDirtyNext = 0;
    src.vgpuStageBox.fill(0);
    src.vgpuStageBoxValid.fill(0);
}

/// Current frame's dirty bounding box clipped to the frame. No rects, or rects
/// that clip to nothing, mean the whole frame (safe fallback).
fn dirty_box_from_rects(
    rects: *const crate::fb::Rect,
    nrects: u32,
    width: u32,
    height: u32,
) -> Option<crate::fb::PresentRegion> {
    let full = crate::fb::PresentRegion::full(width, height)?;
    if rects.is_null() || nrects == 0 {
        return Some(full);
    }
    // SAFETY: the caller passes nrects RECTs at rects when rects is non-null.
    let slice = unsafe { core::slice::from_raw_parts(rects, nrects as usize) };
    Some(crate::fb::PresentRegion::from_rects(slice, width, height).unwrap_or(full))
}

/// Bounding box of `current` and the two most recent stored frame boxes; ring
/// slot `next` is the oldest (3 presents ago) and is about to be overwritten.
fn union_dirty_history(
    storage: &[i32],
    next: usize,
    current: crate::fb::PresentRegion,
) -> crate::fb::PresentRegion {
    let mut region = current;
    for k in 1..=2 {
        let idx = (next + k) % BLT_DIRTY_AGE;
        if let Some(b) = box_at(storage, idx) {
            region = region.union(b);
        }
    }
    region
}

/// Chooses the partial copy region: the union unless the target staging slot
/// is not primed yet (never written since allocation/resize: full copy needed)
/// or the union covers more than 60 % of the frame.
fn cap_dirty_region(
    union: crate::fb::PresentRegion,
    full: crate::fb::PresentRegion,
    slot_primed: bool,
) -> crate::fb::PresentRegion {
    if !slot_primed || union.area() * 100 > full.area() * BLT_DIRTY_MAX_PCT {
        full
    } else {
        union
    }
}

/// Byte spans for reading `region` out of a full `width`x`height` 32-bit
/// source (pitch `pitch`) and writing it into a full row-bytes destination.
/// Returns (dst_off, dst_end, src_off, src_end).
fn subrect_span_bpp(
    row_bytes: usize,
    pitch: usize,
    width: usize,
    height: usize,
    src_bpp: usize,
    region: crate::fb::PresentRegion,
) -> Option<(usize, usize, usize, usize)> {
    if region.x0 < 0 || region.y0 < 0 || region.x1 < 0 || region.y1 < 0 {
        return None;
    }
    let x = region.x0 as usize;
    let y = region.y0 as usize;
    let w = region.width() as usize;
    let h = region.height() as usize;
    if w == 0 || h == 0 || x.checked_add(w)? > width || y.checked_add(h)? > height {
        return None;
    }
    let dst_sub_row = w.checked_mul(4)?;
    let src_sub_row = w.checked_mul(src_bpp)?;
    if dst_sub_row > row_bytes || src_sub_row > pitch {
        return None;
    }
    let dst_off = y.checked_mul(row_bytes)?.checked_add(x.checked_mul(4)?)?;
    let dst_len = (h - 1).checked_mul(row_bytes)?.checked_add(dst_sub_row)?;
    let src_off = y.checked_mul(pitch)?.checked_add(x.checked_mul(src_bpp)?)?;
    let src_len = (h - 1).checked_mul(pitch)?.checked_add(src_sub_row)?;
    Some((
        dst_off,
        dst_off.checked_add(dst_len)?,
        src_off,
        src_off.checked_add(src_len)?,
    ))
}

#[cfg(test)]
fn subrect_span(
    row_bytes: usize,
    pitch: usize,
    width: usize,
    height: usize,
    region: crate::fb::PresentRegion,
) -> Option<(usize, usize, usize, usize)> {
    subrect_span_bpp(row_bytes, pitch, width, height, 4, region)
}

/// One coherent virgl 3D allocation for blt sources (see `vgpuBltSource`); 0 on
/// failure.
unsafe fn blt_coherent_alloc(
    p_d: *mut tr::TRITON_DEVICE,
    width: u32,
    height: u32,
) -> tr::D3DKMT_HANDLE {
    // SAFETY: zero-initialises this POD C struct/stack buffer.
    let mut axe: wh::VIOGPU_CREATE_ALLOCATION_EXCHANGE_EX = unsafe { zeroed() };
    axe.LookupCookie = crate::kmt::vgpuMintAllocCookie();
    axe.Base.Type = wh::VIOGPU_RESOURCE_TYPE_3D;
    {
        let ax = &mut axe.Base;
        // Initialises the POD VIOGPU_RESOURCE_3D option union fields in the
        // local allocation request (union field writes are safe).
        ax.__bindgen_anon_1.Options3D.target = 2; // PIPE_TEXTURE_2D
        ax.__bindgen_anon_1.Options3D.format = VIRGL_FORMAT_B8G8R8X8_UNORM;
        ax.__bindgen_anon_1.Options3D.bind = tr::VIRGL_BIND_RENDER_TARGET
            | tr::VIRGL_BIND_SAMPLER_VIEW
            | tr::VIRGL_BIND_DISPLAY_TARGET
            | tr::VIRGL_BIND_SCANOUT;
        ax.__bindgen_anon_1.Options3D.width = width;
        ax.__bindgen_anon_1.Options3D.height = height;
        ax.__bindgen_anon_1.Options3D.depth = 1;
        ax.__bindgen_anon_1.Options3D.array_size = 1;
        ax.__bindgen_anon_1.Options3D.flags = tr::VIRGL_RESOURCE_FLAG_MAP_COHERENT;
        ax.Size = (width as u64) * (height as u64) * 4;
    }

    // SAFETY: p_d is the caller's live device.
    let (alloc_cb, h_rt) = unsafe {
        (
            (*p_d).KTCallbacks.pfnAllocateCb,
            (*p_d).hRTDevice.handle,
        )
    };
    let Some(alloc_cb) = alloc_cb else {
        return 0;
    };
    // SAFETY: zero-initialises this POD C struct/stack buffer.
    let mut ai: tr::D3DDDI_ALLOCATIONINFO2 = unsafe { zeroed() };
    ai.pPrivateDriverData = &mut axe as *mut wh::VIOGPU_CREATE_ALLOCATION_EXCHANGE_EX as *mut c_void;
    ai.PrivateDriverDataSize = size_of::<wh::VIOGPU_CREATE_ALLOCATION_EXCHANGE_EX>() as u32;
    // SAFETY: zero-initialises this POD C struct/stack buffer.
    let mut cb: tr::D3DDDICB_ALLOCATE = unsafe { zeroed() };
    cb.NumAllocations = 1;
    // Writes the allocation-info pointer into the POD request union.
    cb.__bindgen_anon_1.pAllocationInfo2 = &mut ai;
    // SAFETY: alloc_cb is pfnAllocateCb, cb is a valid allocation request and
    // ai points at the private data above.
    let hr = unsafe { alloc_cb(h_rt, &mut cb) };
    if failed(hr) || ai.hAllocation == 0 {
        static N: AtomicI32 = AtomicI32::new(0);
        if inc_guarded(&N, 3) {
            tr_log!(
                "vgpu: blt source: coherent {}x{} allocation failed 0x{:08x}",
                width,
                height,
                hr as u32
            );
        }
        return 0;
    }
    // SAFETY: tritonKmRequestResidency is the Triton paging helper and p_d's
    // KM object is live for this device.
    unsafe { tritonKmRequestResidency(&mut (*p_d).Km, ai.hAllocation) };
    // GpuMmu: the KMD attaches a TYPE_3D allocation's guest pages to the host
    // resource only from UPDATE_PAGE_TABLE, i.e. once it has a GPU VA.
    // SAFETY: p_d is the caller's live device; read the map callback, RT
    // handle and paging queue.
    let (map_cb, h_rt, h_paging) = unsafe {
        (
            (*p_d).KTCallbacks.pfnMapGpuVirtualAddressCb,
            (*p_d).hRTDevice.handle,
            (*p_d).Km.hPagingQueue,
        )
    };
    if let (Some(map_cb), true) = (map_cb, h_paging != 0) {
        // SAFETY: zero-initialises this POD C struct/stack buffer.
        let mut mv: tr::D3DDDI_MAPGPUVIRTUALADDRESS = unsafe { zeroed() };
        mv.hPagingQueue = h_paging;
        mv.hAllocation = ai.hAllocation;
        // SAFETY: Fills POD fields in the local mmap request from the validated allocation.
        unsafe {
            mv.SizeInPages = axe.Base.Size.div_ceil(4096);
            mv.Protection
                .__bindgen_anon_1
                .__bindgen_anon_1
                .set_Write(1);
        }
        // SAFETY: map_cb is pfnMapGpuVirtualAddressCb and mv is a valid mmap
        // request referring to the new allocation.
        let mhr = unsafe { map_cb(h_rt, &mut mv) };
        // SAFETY: tritonKmWaitPaging is the Triton paging helper and p_d's KM
        // object is live for this device.
        unsafe { tritonKmWaitPaging(&mut (*p_d).Km, mhr, mv.PagingFenceValue) };
        tr_log!(
            "vgpu: blt source: alloc=0x{:x} {}x{} map hr=0x{:08x} va=0x{:x}",
            ai.hAllocation,
            width,
            height,
            mhr as u32,
            mv.VirtualAddress
        );
    } else {
        let cb_ptr = map_cb.map(|f| f as usize).unwrap_or(0);
        tr_log!(
            "vgpu: blt source: no GPU VA map (cb={:p} queue=0x{:x})",
            cb_ptr as *const c_void,
            h_paging
        );
    }
    ai.hAllocation
}

/// Releases per-resource blt staging: staging-ring textures, coherent slots
/// and timing state. `r` is borrowed exclusively for the call.
///
/// # Safety
/// `p_d` must point to a live `TRITON_DEVICE` (the device that created `r`'s
/// coherent allocations); `r` must be exclusively borrowed for the call.
pub(crate) unsafe fn release_source(
    p_d: *mut tr::TRITON_DEVICE,
    r: &mut tr::TRITON_RESOURCE,
) {
    // Drop this resource's #9 descriptor cache entries before any field is
    // reset; tritonDestroyResource calls this before the TRITON_RESOURCE
    // memory can be reused.
    crate::fb::desc_cache_invalidate(r as *mut tr::TRITON_RESOURCE as usize);
    for slot in r.pVgpuStagingRing.iter_mut() {
        let tex = *slot;
        *slot = core::ptr::null_mut();
        if !tex.is_null() {
            // SAFETY: tex is a live COM texture reference handed to ComPtr.
            let _ = unsafe { ComPtr::<crate::com::D3d11Texture2D>::from_raw(tex as *mut c_void) };
        }
    }
    r.vgpuStagingNext = 0;
    r.vgpuBltFrames = 0;
    r.vgpuFastRun = 0;
    r.vgpuLastBltQpc = 0;
    reset_dirty_history(r);
    // SAFETY: retires parked handles; all queued devices are live at this point.
    unsafe { retire_pending() };
    for i in 0..VGPU_BLT_SOURCE_RING {
        let (Some(h_slot), Some(va_slot)) =
            (r.hVgpuCoherent.get_mut(i), r.pVgpuCoherentVa.get_mut(i))
        else {
            continue;
        };
        let h = *h_slot;
        let va = *va_slot;
        *va_slot = core::ptr::null_mut();
        *h_slot = 0;
        if !va.is_null() && h != 0 {
            // SAFETY: p_d is the caller's live device and h is its coherent
            // handle (the mapping for h existed, so h is live).
            unsafe { unlock_slot(p_d, h) };
        }
        // SAFETY: p_d is the caller's live device and h is its coherent handle.
        unsafe { dealloc_deferred(p_d, h) };
    }
    r.vgpuCoherentNext = 0;
    r.vgpuCoherentW = 0;
    r.vgpuCoherentH = 0;
}

#[no_mangle]
pub unsafe extern "C" fn vgpuBltSourceRelease(p_d: *mut tr::TRITON_DEVICE, r: *mut tr::TRITON_RESOURCE) {
    if r.is_null() {
        return;
    }
    // SAFETY: r is non-null and the caller owns a live TRITON_RESOURCE.
    let r = unsafe { &mut *r };
    // SAFETY: p_d is the caller's live device and r is the resource's
    // TRITON_RESOURCE, borrowed for the release call.
    unsafe { release_source(p_d, r) };
}

#[no_mangle]
pub unsafe extern "C" fn vgpuBltSource(
    p_d: *mut tr::TRITON_DEVICE,
    src: *mut tr::TRITON_RESOURCE,
    p_async: *mut winapi::BOOL,
    allow_pipeline: winapi::BOOL,
    rects: *const crate::fb::Rect,
    nrects: u32,
) -> tr::D3DKMT_HANDLE {
    if !p_async.is_null() {
        // SAFETY: p_async is a caller-provided out-pointer checked non-null.
        unsafe { *p_async = 0 };
    }
    // SAFETY: retires parked handles; all queued devices are live at this point.
    unsafe { retire_pending() };
    if p_d.is_null() || src.is_null() {
        return 0;
    }
    let src_ptr = src;
    // SAFETY: src is non-null and the caller owns a live TRITON_RESOURCE.
    let src = unsafe { &mut *src };
    // the companion holds the resolved / single-subresource copy of the frame
    let copy_src = if !src.pPresentCompanion.is_null() {
        src.pPresentCompanion
    } else {
        src.pResource
    };
    // SAFETY: p_d is non-null and the caller owns a live TRITON_DEVICE; read
    // the device pointers and callback presence for the present path.
    let (p_dev1, p_ctx1, has_cbs) = unsafe {
        (
            (*p_d).pDev1,
            (*p_d).pCtx1,
            (*p_d).KTCallbacks.pfnAllocateCb.is_some()
                && (*p_d).KTCallbacks.pfnLockCb.is_some()
                && (*p_d).KTCallbacks.pfnUnlockCb.is_some(),
        )
    };
    if copy_src.is_null() || p_dev1.is_null() || p_ctx1.is_null() || !has_cbs {
        return 0;
    }

    // Query the texture interface first: a non-texture resource fails the QI,
    // leaving the descriptor zeroed like the old GetDesc fallback.
    // SAFETY: zero-initialises this POD C struct/stack buffer.
    let mut d: tr::D3D11_TEXTURE2D_DESC = unsafe { zeroed() };
    // SAFETY: copy_src is the resource's live pResource pointer (checked
    // non-null above) / its live companion, and src_ptr is the owning live
    // TRITON_RESOURCE.
    if let Some(desc) = unsafe { crate::fb::texture2d_desc_cached(src_ptr, copy_src) } {
        d = desc;
    }
    let format = PixelFormat::classify(d.Format);
    let swizzle = format.needs_swizzle();
    let needs_msaa_resolve = d.SampleDesc.Count > 1;
    if d.SampleDesc.Count == 0 || !format.is_supported() {
        static N: AtomicI32 = AtomicI32::new(0);
        if inc_guarded(&N, 3) {
            tr_log!(
                "vgpu: blt source: unsupported fmt={} samples={}",
                d.Format,
                d.SampleDesc.Count
            );
        }
        return 0;
    }
    let resolve_fmt = msaa_resolve_format(d.Format);
    // Owning COM reference keeps the resolve texture alive across CTX_LOCK
    // even if another thread evicts it from RESOLVE_CACHE or purges the device.
    let resolve_owner = if needs_msaa_resolve {
        // SAFETY: p_d and p_dev1 are live; returns an owning AddRef'd ComPtr.
        match unsafe { acquire_resolve_texture(p_d, p_dev1, d.Width, d.Height, resolve_fmt) } {
            Some(tx) => Some(tx),
            None => {
                static N: AtomicI32 = AtomicI32::new(0);
                if inc_guarded(&N, 3) {
                    tr_log!(
                        "vgpu: blt source: MSAA resolve alloc failed {}x{} fmt={} samples={}",
                        d.Width,
                        d.Height,
                        d.Format,
                        d.SampleDesc.Count
                    );
                }
                return 0;
            }
        }
    } else {
        None
    };
    let resolve_tex = resolve_owner
        .as_ref()
        .map_or(core::ptr::null_mut(), |tx| tx.raw() as *mut tr::ID3D11Resource);

    if src.vgpuCoherentW != d.Width || src.vgpuCoherentH != d.Height || src.hVgpuCoherent[0] == 0 {
        // SAFETY: p_d is the live device and src is the borrowed resource.
        unsafe { release_source(p_d, src) };
        for k in 0..VGPU_BLT_SOURCE_RING {
            // SAFETY: p_d is the live device; allocates one coherent allocation.
            let alloc = unsafe { blt_coherent_alloc(p_d, d.Width, d.Height) };
            let Some(h_slot) = src.hVgpuCoherent.get_mut(k) else {
                // SAFETY: p_d is the live device and src is the borrowed resource.
                unsafe { release_source(p_d, src) };
                return 0;
            };
            *h_slot = alloc;
            if alloc == 0 {
                // SAFETY: p_d is the live device and src is the borrowed resource.
                unsafe { release_source(p_d, src) };
                return 0;
            }
            if blt_persistent_map() {
                // SAFETY: p_d is the live device and alloc is its new coherent
                // allocation handle.
                let va = unsafe { lock_slot(p_d, alloc) };
                let Some(va_slot) = src.pVgpuCoherentVa.get_mut(k) else {
                    // SAFETY: p_d is the live device and src is the borrowed resource.
                    unsafe { release_source(p_d, src) };
                    return 0;
                };
                *va_slot = va;
                if va.is_null() {
                    // SAFETY: p_d is the live device and src is the borrowed resource.
                    unsafe { release_source(p_d, src) };
                    return 0;
                }
            }
        }
        let mut sd = d;
        sd.MipLevels = 1;
        sd.ArraySize = 1;
        sd.SampleDesc.Count = 1;
        sd.SampleDesc.Quality = 0;
        sd.Usage = winapi::D3D11_USAGE_STAGING;
        sd.BindFlags = 0;
        sd.CPUAccessFlags = winapi::D3D11_CPU_ACCESS_READ;
        sd.MiscFlags = 0;
        for k in 0..VGPU_BLT_STAGING_RING {
            // SAFETY: p_dev1 is p_d's live ID3D11Device1 and sd is a valid
            // staging-texture descriptor.
            match unsafe { crate::com::create_texture2d(p_dev1, &sd) } {
                Ok(tx) => {
                    let Some(slot) = src.pVgpuStagingRing.get_mut(k) else {
                        // SAFETY: p_d is the live device and src is the borrowed resource.
                        unsafe { release_source(p_d, src) };
                        return 0;
                    };
                    *slot = tx.into_raw() as *mut tr::ID3D11Texture2D;
                }
                Err(_) => {
                    // SAFETY: p_d is the live device and src is the borrowed resource.
                    unsafe { release_source(p_d, src) };
                    return 0;
                }
            }
        }
        src.vgpuCoherentW = d.Width;
        src.vgpuCoherentH = d.Height;
    }

    let Some(full_region) = crate::fb::PresentRegion::full(d.Width, d.Height) else {
        return 0;
    };
    let stg_slot = (src.vgpuStagingNext as usize) % VGPU_BLT_STAGING_RING;
    let dirty_enabled = crate::config::config().blt_dirty_rects;
    let mut copy_region = full_region;
    if dirty_enabled {
        if src.vgpuDirtyValid == 0
            || src.vgpuDirtyW != d.Width
            || src.vgpuDirtyH != d.Height
        {
            reset_dirty_history(src);
            src.vgpuDirtyValid = 1;
            src.vgpuDirtyW = d.Width;
            src.vgpuDirtyH = d.Height;
        }
        let current_box = dirty_box_from_rects(rects, nrects, d.Width, d.Height)
            .unwrap_or(full_region);
        let next = (src.vgpuDirtyNext as usize) % BLT_DIRTY_AGE;
        let union = union_dirty_history(&src.vgpuDirtyBox, next, current_box);
        // A slot never written since allocation/resize cannot be updated
        // partially: the rest of it would hold stale/foreign pixels.
        let slot_primed = src.vgpuStageBoxValid.get(stg_slot).copied().unwrap_or(0) != 0;
        copy_region = cap_dirty_region(union, full_region, slot_primed);
        store_box(&mut src.vgpuDirtyBox, next, current_box);
        src.vgpuDirtyNext = ((next + 1) % BLT_DIRTY_AGE) as u32;
    }

    let mut bt = [0i64; 5];
    // #11: the first QPC always runs — it feeds the fast-run pipelining gate;
    // the four timing-only QPCs and the stats mutex are skipped when stats
    // are disabled (`Stats=0` / `VGPU_STATS=0`).
    let stats_on = crate::stats::stats_enabled();
    // SAFETY: QueryPerformanceCounter writes through a valid stack pointer.
    unsafe { winapi::QueryPerformanceCounter(&mut bt[0]) };
    // Pipelining: after a short run of presents less than 50 ms apart
    // (sustained animation, not a startup/recovery burst), ship a frame whose
    // staging copy was queued (and flushed early, see P1) one or two presents
    // ago and has finished, instead of waiting for this one. With hysteresis
    // (#5) a single slow frame decays the run instead of resetting it, and
    // only an idle gap over 250 ms hard-resets it.
    let qpf = crate::stats::qpf();
    let hysteresis = blt_hysteresis();
    let last_qpc = src.vgpuLastBltQpc;
    let fast_now = last_qpc != 0 && bt[0].saturating_sub(last_qpc) < qpf / BLT_FAST_DIV;
    let new_fast = next_blt_fast_run(
        src.vgpuFastRun,
        last_qpc,
        bt[0],
        qpf,
        hysteresis,
    );
    src.vgpuFastRun = new_fast;
    src.vgpuLastBltQpc = bt[0];
    let depth = blt_pipeline();
    // Flip-model windowed swapchains can ship the frame written `depth`
    // presents ago. A blt-model swapchain has a single back buffer the app
    // redraws as soon as Present returns, so only the one-present pipeline is
    // used there.
    let eff_depth = if allow_pipeline != 0 {
        depth
    } else if depth > 1 {
        1
    } else {
        depth
    };
    let blt_frames = src.vgpuBltFrames;
    let cur = src
        .pVgpuStagingRing
        .get(stg_slot)
        .copied()
        .unwrap_or(core::ptr::null_mut());
    let pipelined = blt_pipelined(eff_depth, blt_frames, new_fast, fast_now, hysteresis);
    let readback_slot = if pipelined {
        let offset = (eff_depth as usize) % VGPU_BLT_STAGING_RING;
        (stg_slot + VGPU_BLT_STAGING_RING - offset) % VGPU_BLT_STAGING_RING
    } else {
        stg_slot
    };
    let readback = src
        .pVgpuStagingRing
        .get(readback_slot)
        .copied()
        .unwrap_or(cur);
    let readback_region = if dirty_enabled {
        if readback_slot == stg_slot {
            copy_region
        } else if src.vgpuStageBoxValid.get(readback_slot).copied().unwrap_or(0) != 0 {
            box_at(&src.vgpuStageBox, readback_slot).unwrap_or(full_region)
        } else {
            full_region
        }
    } else {
        full_region
    };
    let ctx = p_ctx1;
    // Serialize only the context calls (copy + early flush) with the async
    // worker's Map/Unmap; the lock is released before the CPU copy/swizzle so
    // the worker and a concurrent present are not stalled by the memcpy.
    {
        let _ctx = crate::fb::lock_ctx();
        let effective_src = if needs_msaa_resolve {
            // SAFETY: ctx, resolve_tex, and copy_src are live under CTX_LOCK.
            if let Some(resolve) = unsafe { (*(*ctx).lpVtbl).ResolveSubresource } {
                // SAFETY: resolve is ctx's ResolveSubresource vtable slot and
                // resolve_tex/copy_src are live under CTX_LOCK.
                unsafe { resolve(ctx, resolve_tex, 0, copy_src, 0, resolve_fmt) };
                resolve_tex
            } else {
                return 0;
            }
        } else {
            copy_src
        };
        // SAFETY: ctx is the live ID3D11DeviceContext1; read vtable slot.
        let copy_sub = unsafe { (*(*ctx).lpVtbl).CopySubresourceRegion };
        if let Some(copy) = copy_sub {
            let full_copy = copy_region == full_region;
            let dst_x = copy_region.x0 as u32;
            let dst_y = copy_region.y0 as u32;
            let src_box = if full_copy {
                None
            } else {
                Some(copy_region.to_box())
            };
            let box_ptr = match src_box.as_ref() {
                Some(b) => b as *const tr::D3D11_BOX,
                None => core::ptr::null(),
            };
            // SAFETY: copy is the context's CopySubresourceRegion, both resources
            // are live; box_ptr is null (full copy) or points to the valid stack
            // box for a sub-rect copy.
            unsafe {
                copy(
                    ctx,
                    cur as *mut tr::ID3D11Resource,
                    0,
                    dst_x,
                    dst_y,
                    0,
                    effective_src,
                    0,
                    box_ptr,
                );
            }
            if dirty_enabled {
                store_box(&mut src.vgpuStageBox, stg_slot, copy_region);
                if let Some(v) = src.vgpuStageBoxValid.get_mut(stg_slot) {
                    *v = 1;
                }
            }
        }
        // P1: submit the batch now so the GPU executes the copy while this
        // thread's previous frame memcpy / KMD blt present is still running.
        // With hysteresis (#5) only a pipelined present pays for the flush.
        if blt_should_early_flush(pipelined, blt_early_flush(), hysteresis) {
            // SAFETY: ctx is the live device context; read vtable slot.
            let flush = unsafe { (*(*ctx).lpVtbl).Flush };
            if let Some(flush) = flush {
                // SAFETY: flush is the context's Flush and ctx is live.
                unsafe { flush(ctx) };
            }
        }
    }
    src.vgpuStagingNext = ((stg_slot + 1) % VGPU_BLT_STAGING_RING) as u32;
    src.vgpuBltFrames += 1;
    // RAII Map/Unmap: acquire takes CTX_LOCK only around Map and releases it
    // while the readback is read; Drop re-acquires CTX_LOCK for Unmap.
    // SAFETY: ctx is the live ID3D11DeviceContext1, readback is the live
    // staging texture from the resource ring and no CTX_LOCK is held here.
    let mapped = match unsafe {
        MappedTexture::acquire(
            ctx,
            readback as *mut tr::ID3D11Resource,
            d.Width,
            d.Height,
        )
    } {
        Ok(m) => m,
        Err(_) => return 0,
    };
    if stats_on {
        // SAFETY: QueryPerformanceCounter writes through a valid stack pointer.
        unsafe { winapi::QueryPerformanceCounter(&mut bt[1]) };
    }

    // next ring slot: the previous presents' slots may still be waiting in the
    // KMD for DWM's next frame boundary
    let slot = (src.vgpuCoherentNext as usize) % VGPU_BLT_SOURCE_RING;
    let coherent = src.hVgpuCoherent.get(slot).copied().unwrap_or(0);
    let persistent_va = src
        .pVgpuCoherentVa
        .get(slot)
        .copied()
        .unwrap_or(core::ptr::null_mut());
    src.vgpuCoherentNext = ((slot + 1) % VGPU_BLT_SOURCE_RING) as u32;
    // P2: slots mapped for the resource lifetime skip the per-present
    // pfnLockCb/pfnUnlockCb; a slot whose persistent lock failed falls back to
    // the per-present LockedSlot below.
    let mut locked: Option<LockedSlot> = None;
    let mut dst_ptr = persistent_va;
    let mut hr: HRESULT = winapi::S_OK;
    if dst_ptr.is_null() {
        // SAFETY: p_d is the live device that allocated the coherent handle.
        let (lock_hr, slot_lock) = unsafe { LockedSlot::acquire(p_d, coherent) };
        hr = lock_hr;
        if let Some(slot_lock) = slot_lock {
            dst_ptr = slot_lock.data();
            locked = Some(slot_lock);
        } else {
            dst_ptr = core::ptr::null_mut();
        }
    }
    if stats_on {
        // SAFETY: QueryPerformanceCounter writes through a valid stack pointer.
        unsafe { winapi::QueryPerformanceCounter(&mut bt[2]) };
    }
    bt[3] = bt[2];
    let mut ret: tr::D3DKMT_HANDLE = 0;
    if failed(hr) || dst_ptr.is_null() {
        static N: AtomicI32 = AtomicI32::new(0);
        if inc_guarded(&N, 5) {
            tr_log!(
                "vgpu: blt source: Lock(0x{:x}) failed 0x{:08x}",
                coherent,
                hr as u32
            );
        }
    }
    if succeeded(hr) && !dst_ptr.is_null() {
        if matches!(format, PixelFormat::Rgba8 | PixelFormat::Bgra8)
            && crate::tearcheck::tearcheck_enabled()
        {
            if let Some(px) = mapped.pixel_ptr(readback_region.x0 as u32, readback_region.y0 as u32) {
                // SAFETY: px is the top-left of the readback box in the mapped
                // buffer; tearcheck reads only that box with the mapped pitch.
                unsafe {
                    crate::tearcheck::tearcheck(
                        px,
                        mapped.row_pitch(),
                        readback_region.width() as i32,
                        readback_region.height() as i32,
                        d.Format,
                    );
                }
            }
        }
        let height = d.Height as usize;
        let pitch = mapped.row_pitch() as usize;
        // The mapped host texture is uncached on Intel hosts, so read it once
        // with the streaming copy and swizzle in the (cached) destination; one
        // pass everywhere else.
        let two_pass = swizzle && crate::simd::gpu_memory_uncached();
        if let Some(row_bytes) = (d.Width as usize).checked_mul(4) {
            if let (Some(total), Some(src_bytes)) = (
                row_bytes.checked_mul(height),
                mapped.as_bytes_bpp(format.bytes_per_pixel()),
            ) {
                // SAFETY: dst_ptr is the coherent slot mapping (persistent or
                // held by `locked`) sized Width*Height*4 bytes by
                // blt_coherent_alloc; `locked` is dropped after this use.
                let dst_bytes = unsafe {
                    core::slice::from_raw_parts_mut(dst_ptr as *mut u8, total)
                };
                if let Some((dst_off, dst_end, src_off, src_end)) = subrect_span_bpp(
                    row_bytes,
                    pitch,
                    d.Width as usize,
                    height,
                    format.bytes_per_pixel(),
                    readback_region,
                ) {
                    let sub_w = readback_region.width() as usize;
                    let sub_row_bytes = sub_w * 4;
                    let rows = readback_region.height() as usize;
                    if let (Some(dst_sub), Some(src_sub)) = (
                        dst_bytes.get_mut(dst_off..dst_end),
                        src_bytes.get(src_off..src_end),
                    ) {
                        match format {
                            PixelFormat::Rgb10A2 => {
                                crate::simd::rgb10a2_to_bgra8_rows(
                                    dst_sub,
                                    row_bytes,
                                    src_sub,
                                    pitch,
                                    sub_w,
                                    rows,
                                );
                            }
                            PixelFormat::Rgba16F => {
                                crate::simd::rgba16f_to_bgra8_rows(
                                    dst_sub,
                                    row_bytes,
                                    src_sub,
                                    pitch,
                                    sub_w,
                                    rows,
                                );
                            }
                            PixelFormat::Rgba8 if swizzle && two_pass => {
                                // Fused one-pass streaming copy + swizzle on
                                // write-combined sources (falls back to copy then
                                // in-place swizzle when the CPU lacks SSE4.1/AVX2).
                                crate::simd::copy_swizzle_rows(
                                    dst_sub,
                                    row_bytes,
                                    src_sub,
                                    pitch,
                                    sub_row_bytes,
                                    rows,
                                );
                            }
                            PixelFormat::Rgba8 => {
                                crate::simd::swizzle_rows(
                                    dst_sub,
                                    row_bytes,
                                    src_sub,
                                    pitch,
                                    sub_row_bytes,
                                    rows,
                                );
                            }
                            // Bgra8 (and defensive Other fallback, filtered earlier by is_supported) copy rows verbatim.
                            PixelFormat::Bgra8 | PixelFormat::Other => {
                                crate::simd::copy_rows(
                                    dst_sub,
                                    row_bytes,
                                    src_sub,
                                    pitch,
                                    sub_row_bytes,
                                    rows,
                                );
                            }
                        }
                    }
                }
            }
        }
        {
            static N: AtomicI32 = AtomicI32::new(0);
            if d.Width >= 2000
                && matches!(
                    format,
                    PixelFormat::Rgba8 | PixelFormat::Bgra8 | PixelFormat::Rgb10A2
                )
                && inc_guarded(&N, 6)
            {
                let c = mapped.pixel_rgba(d.Width / 2, d.Height / 2).unwrap_or(0);
                let corner = mapped.pixel_rgba(0, 0).unwrap_or(0);
                tr_log!(
                    "vgpu: blt source {}x{} fmt={} center=0x{:08x} corner=0x{:08x} alloc=0x{:x}",
                    d.Width,
                    d.Height,
                    d.Format,
                    c,
                    corner,
                    coherent
                );
            }
        }
        if stats_on {
            // SAFETY: QueryPerformanceCounter writes through a valid stack pointer.
            unsafe { winapi::QueryPerformanceCounter(&mut bt[3]) };
        }
        // Unlocks the per-present slot (no-op for persistent mappings) before
        // the readback texture is unmapped, matching the old unlock order.
        drop(locked);
        ret = coherent;
    } else {
        static N: AtomicI32 = AtomicI32::new(0);
        if inc_guarded(&N, 3) {
            tr_log!("vgpu: blt source: lock failed 0x{:08x}", hr as u32);
        }
    }
    // `MappedTexture` re-acquires CTX_LOCK and unmaps the readback texture in
    // Drop before the final timestamp/stats.
    drop(mapped);
    if stats_on {
        // SAFETY: QueryPerformanceCounter writes through a valid stack pointer.
        unsafe { winapi::QueryPerformanceCounter(&mut bt[4]) };
        // SAFETY: bt is a valid 5-element QPC timestamp array.
        unsafe { crate::stats::vgpu_blt_stats(d.Width, d.Height, bt.as_ptr()) };
    }
    ret
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicU32;

    #[test]
    fn locked_slot_drop_unlocks_exactly_once() {
        static UNLOCKS: AtomicU32 = AtomicU32::new(0);
        unsafe extern "C" fn fake_unlock(h: HANDLE, req: *const tr::D3DDDICB_UNLOCK) -> HRESULT {
            assert!(!h.is_null());
            // SAFETY: the test passes a valid single-allocation unlock request.
            let req = unsafe { &*req };
            assert_eq!(req.NumAllocations, 1);
            // SAFETY: phAllocations points at the slot's handle when built by
            // unlock_request, and the test constructs the slot with handle 7.
            assert_eq!(unsafe { *req.phAllocations }, 7);
            UNLOCKS.fetch_add(1, Ordering::SeqCst);
            winapi::S_OK
        }
        let slot = LockedSlot {
            unlock: Some(fake_unlock),
            h_rt: 0x1234usize as HANDLE,
            h: 7,
            data: core::ptr::null_mut(),
        };
        assert_eq!(UNLOCKS.load(Ordering::SeqCst), 0);
        drop(slot);
        assert_eq!(UNLOCKS.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn locked_slot_without_unlock_callback_drops_clean() {
        let slot = LockedSlot {
            unlock: None,
            h_rt: core::ptr::null_mut(),
            h: 9,
            data: core::ptr::null_mut(),
        };
        drop(slot);
    }

    #[test]
    fn locked_slot_acquire_rejects_null_device() {
        // SAFETY: null device is rejected before any dereference.
        let (hr, slot) = unsafe { LockedSlot::acquire(core::ptr::null_mut(), 5) };
        assert!(failed(hr));
        assert!(slot.is_none());
    }

    #[test]
    fn retire_drain_serializes_retire_and_purge() {
        use std::sync::mpsc;
        use std::thread;
        use std::time::Duration;

        // Holding RETIRE_DRAIN blocks a concurrent retire_pending().
        let (tx, rx) = mpsc::channel();
        let guard = drain_lock();
        let handle = thread::spawn(move || {
            // SAFETY: no device entries are queued in the test process, so
            // retire_pending only takes the drain and RETIRE locks.
            unsafe { retire_pending() };
            let _ = tx.send(());
        });
        assert!(rx.recv_timeout(Duration::from_millis(150)).is_err());
        drop(guard);
        assert!(rx.recv_timeout(Duration::from_secs(2)).is_ok());
        handle.join().unwrap();

        // Holding RETIRE_DRAIN also blocks purge_device(); the fake device has
        // no queued entries so it is never dereferenced.
        let (tx, rx) = mpsc::channel();
        let guard = drain_lock();
        let handle = thread::spawn(move || {
            // SAFETY: purge_device only takes the drain lock for a non-null
            // device with no queued RETIRE entries and never dereferences it.
            unsafe { purge_device(core::ptr::dangling_mut::<tr::TRITON_DEVICE>()) };
            let _ = tx.send(());
        });
        assert!(rx.recv_timeout(Duration::from_millis(150)).is_err());
        drop(guard);
        assert!(rx.recv_timeout(Duration::from_secs(2)).is_ok());
        handle.join().unwrap();
    }

    #[test]
    fn retire_queue_take_for_device_splits_entries() {
        let mut q = RetireQueue::new();
        assert!(q.push(0x1000, 11));
        assert!(q.push(0x2000, 22));
        assert!(q.push(0x1000, 33));
        assert!(q.push(0x3000, 44));
        let mine = q.take_for_device(0x1000);
        assert_eq!(mine, vec![(0x1000, 11), (0x1000, 33)]);
        assert_eq!(q.entries, vec![(0x2000, 22), (0x3000, 44)]);
        assert!(q.take_for_device(0x4000).is_empty());
        assert_eq!(q.entries.len(), 2);
        let all = q.take_all();
        assert_eq!(all, vec![(0x2000, 22), (0x3000, 44)]);
        assert!(q.entries.is_empty());
    }

    #[test]
    fn blt_hysteresis_decays_instead_of_resetting() {
        // QPF 10 MHz -> 50 ms = 500_000 ticks, 250 ms = 2_500_000 ticks.
        let qpf = 10_000_000i64;
        let fast = 100_000; // 10 ms
        let slow = 600_000; // 60 ms: past the 50 ms fast threshold, under idle
        let idle = 2_600_000; // 260 ms: idle reset
        // No previous present (last_qpc == 0) never counts as fast.
        assert_eq!(next_blt_fast_run(8, 0, fast, qpf, true), 0);
        // A run of 8 fast presents stays 8; one slow frame decays it to 6 with
        // hysteresis, while the legacy mode hard-resets it to 0.
        assert_eq!(next_blt_fast_run(8, 1_000_000, 1_000_000 + fast, qpf, true), 9);
        assert_eq!(next_blt_fast_run(8, 1_000_000, 1_000_000 + slow, qpf, true), 6);
        assert_eq!(next_blt_fast_run(8, 1_000_000, 1_000_000 + slow, qpf, false), 0);
        // Decay saturates at zero; an idle gap over 250 ms hard-resets.
        assert_eq!(next_blt_fast_run(1, 1_000_000, 1_000_000 + slow, qpf, true), 0);
        assert_eq!(next_blt_fast_run(8, 1_000_000, 1_000_000 + idle, qpf, true), 0);
        // Exactly 250 ms is not idle yet (only > 250 ms resets).
        assert_eq!(next_blt_fast_run(8, 1_000_000, 1_000_000 + 2_500_000, qpf, true), 6);
        // The 50 ms boundary: 49 ms is fast, 50 ms is slow.
        assert_eq!(next_blt_fast_run(2, 100_000, 100_000 + 490_000, qpf, true), 3);
        assert_eq!(next_blt_fast_run(2, 100_000, 100_000 + 500_000, qpf, true), 0);
        // No previous present: never counts as fast.
        assert_eq!(next_blt_fast_run(5, 0, 100_000, qpf, true), 0);
        // Saturated clock skew is treated as fast, capped at 1000.
        assert_eq!(next_blt_fast_run(1000, 5_000_000, 4_000_000, qpf, true), 1000);
    }

    #[test]
    fn blt_hysteresis_warmup_and_flush_gating() {
        // Warmup is 8 in both modes.
        assert_eq!(blt_fast_warmup(true), 8);
        assert_eq!(blt_fast_warmup(false), 8);
        assert!(!blt_pipelined(2, 10, 2, true, true));
        assert!(!blt_pipelined(2, 10, 3, true, true));
        assert!(blt_pipelined(2, 10, 8, true, true));
        assert!(!blt_pipelined(2, 10, 7, true, false));
        assert!(blt_pipelined(2, 10, 8, true, false));
        // A slow/settling current present must never ship an older frame.
        assert!(!blt_pipelined(2, 10, 100, false, true));
        assert!(!blt_pipelined(2, 10, 100, false, false));
        // Depth and staging ring must be primed.
        assert!(!blt_pipelined(0, 10, 100, true, true));
        assert!(!blt_pipelined(2, 1, 100, true, true));
        // Early flush runs only when pipelined under hysteresis; legacy keeps
        // the unconditional flush.
        assert!(blt_should_early_flush(true, true, true));
        assert!(!blt_should_early_flush(false, true, true));
        assert!(blt_should_early_flush(false, true, false));
        assert!(!blt_should_early_flush(true, false, true));
        // Recovery after one slow frame with hysteresis: run 8 -> 6 -> 7 -> 8,
        // and only the 8th run pipelines again (legacy resets 8 -> 0).
        let qpf = 10_000_000i64;
        let mut run = 8u32;
        run = next_blt_fast_run(run, 1_000_000, 1_000_000 + 600_000, qpf, true);
        assert!(!blt_pipelined(2, 10, run, true, true));
        run = next_blt_fast_run(run, 1_600_000, 1_600_000 + 10_000, qpf, true);
        assert!(!blt_pipelined(2, 10, run, true, true));
        run = next_blt_fast_run(run, 1_610_000, 1_610_000 + 10_000, qpf, true);
        assert!(blt_pipelined(2, 10, run, true, true));
        assert!(!blt_pipelined(2, 10, next_blt_fast_run(8, 1_000_000, 1_600_000, qpf, false), true, false));
    }

    #[test]
    fn dirty_box_helpers_and_history_union() {
        let mut storage = [0i32; BLT_DIRTY_AGE * 4];
        assert!(box_at(&storage, 0).is_none());
        let a = crate::fb::PresentRegion { x0: 1, y0: 2, x1: 10, y1: 20 };
        let b = crate::fb::PresentRegion { x0: 5, y0: 0, x1: 8, y1: 30 };
        let c = crate::fb::PresentRegion { x0: 0, y0: 0, x1: 2, y1: 2 };
        store_box(&mut storage, 0, a);
        store_box(&mut storage, 1, b);
        assert_eq!(box_at(&storage, 0), Some(a));
        assert_eq!(box_at(&storage, 1), Some(b));
        assert!(box_at(&storage, 2).is_none());
        assert!(box_at(&storage, 99).is_none());
        // next=2: previous two boxes are slots (2+1)%3=0 and (2+2)%3=1.
        let union = union_dirty_history(&storage, 2, c);
        assert_eq!(union, crate::fb::PresentRegion { x0: 0, y0: 0, x1: 10, y1: 30 });
        // next=0: previous boxes are 1 and 2 (slot 2 empty) -> a is the oldest
        // and is not part of the two-frame age union.
        let union2 = union_dirty_history(&storage, 0, c);
        assert_eq!(union2, crate::fb::PresentRegion { x0: 0, y0: 0, x1: 8, y1: 30 });
    }

    #[test]
    fn dirty_region_fallback_threshold_and_unprimed_slot() {
        let full = crate::fb::PresentRegion { x0: 0, y0: 0, x1: 100, y1: 100 };
        let sixty = crate::fb::PresentRegion { x0: 0, y0: 0, x1: 60, y1: 100 };
        let over = crate::fb::PresentRegion { x0: 0, y0: 0, x1: 61, y1: 100 };
        // A staging slot not yet written since allocation/resize always gets
        // the full frame, even for a small dirty box.
        assert_eq!(cap_dirty_region(sixty, full, false), full);
        assert_eq!(cap_dirty_region(over, full, false), full);
        // Exactly 60 % is still partial; over 60 % falls back to full.
        assert_eq!(cap_dirty_region(sixty, full, true), sixty);
        assert_eq!(cap_dirty_region(over, full, true), full);
    }

    #[test]
    fn subrect_span_clips_geometry() {
        let full = crate::fb::PresentRegion { x0: 0, y0: 0, x1: 10, y1: 6 };
        assert_eq!(subrect_span(40, 48, 10, 6, full), Some((0, 240, 0, 280)));
        let sub = crate::fb::PresentRegion { x0: 2, y0: 1, x1: 5, y1: 4 };
        // row_bytes=40, pitch=48: dst (48, end 48+2*40+12=140), src (56, end 56+2*48+12=164)
        assert_eq!(subrect_span(40, 48, 10, 6, sub), Some((48, 140, 56, 164)));
        assert!(subrect_span(40, 48, 10, 6, crate::fb::PresentRegion { x0: 8, y0: 0, x1: 11, y1: 1 }).is_none());
        assert!(subrect_span(40, 48, 10, 6, crate::fb::PresentRegion { x0: 0, y0: 5, x1: 2, y1: 7 }).is_none());
        assert!(subrect_span(40, 48, 10, 6, crate::fb::PresentRegion { x0: -1, y0: 0, x1: 2, y1: 2 }).is_none());
    }

    #[test]
    fn subrect_span_bpp_handles_rgba16f_8bpp() {
        let full = crate::fb::PresentRegion { x0: 0, y0: 0, x1: 10, y1: 6 };
        let (dst_off, dst_end, src_off, src_end) =
            subrect_span_bpp(40, 96, 10, 6, 8, full).unwrap();
        assert_eq!((dst_off, dst_end), (0, 240));
        // 5 * 96 + 10 * 8 = 560 bytes (fits 8bpp mapping, exceeds 4bpp mapping 520)
        assert_eq!((src_off, src_end), (0, 560));
        let len_8bpp = 5 * 96 + 10 * 8;
        let len_4bpp = 5 * 96 + 10 * 4;
        assert!(src_end <= len_8bpp);
        assert!(src_end > len_4bpp);
    }

    #[test]
    fn msaa_resolve_format_converts_typeless_and_preserves_concrete() {
        assert_eq!(
            msaa_resolve_format(winapi::DXGI_FORMAT_R8G8B8A8_TYPELESS),
            winapi::DXGI_FORMAT_R8G8B8A8_UNORM
        );
        assert_eq!(
            msaa_resolve_format(winapi::DXGI_FORMAT_B8G8R8A8_TYPELESS),
            winapi::DXGI_FORMAT_B8G8R8A8_UNORM
        );
        assert_eq!(
            msaa_resolve_format(winapi::DXGI_FORMAT_B8G8R8X8_TYPELESS),
            winapi::DXGI_FORMAT_B8G8R8X8_UNORM
        );
        assert_eq!(
            msaa_resolve_format(winapi::DXGI_FORMAT_R10G10B10A2_TYPELESS),
            winapi::DXGI_FORMAT_R10G10B10A2_UNORM
        );
        assert_eq!(
            msaa_resolve_format(winapi::DXGI_FORMAT_R16G16B16A16_TYPELESS),
            winapi::DXGI_FORMAT_R16G16B16A16_FLOAT
        );
        assert_eq!(
            msaa_resolve_format(winapi::DXGI_FORMAT_B8G8R8A8_UNORM),
            winapi::DXGI_FORMAT_B8G8R8A8_UNORM
        );
    }

    #[repr(C)]
    struct FakeResolveTex {
        vtbl: *const crate::com::UnknownVtbl,
        refs: AtomicU32,
        lock_ptr: *const Mutex<ResolveCache>,
        released_while_locked: core::sync::atomic::AtomicBool,
    }

    unsafe extern "system" fn fake_resolve_qi(
        _this: *mut c_void,
        _iid: *const winapi::Guid,
        _out: *mut *mut c_void,
    ) -> winapi::HRESULT {
        crate::error::Hr::E_NOINTERFACE.raw()
    }

    unsafe extern "system" fn fake_resolve_add_ref(this: *mut c_void) -> u32 {
        // SAFETY: test passes a live FakeResolveTex pointer.
        let obj = unsafe { &*(this as *const FakeResolveTex) };
        obj.refs.fetch_add(1, Ordering::SeqCst) + 1
    }

    unsafe extern "system" fn fake_resolve_release(this: *mut c_void) -> u32 {
        // SAFETY: test passes a live FakeResolveTex pointer.
        let obj = unsafe { &*(this as *const FakeResolveTex) };
        if !obj.lock_ptr.is_null() {
            // SAFETY: test keeps the Mutex alive until after all drops.
            let m = unsafe { &*obj.lock_ptr };
            if m.try_lock().is_err() {
                obj.released_while_locked.store(true, Ordering::SeqCst);
            }
        }
        obj.refs.fetch_sub(1, Ordering::SeqCst).saturating_sub(1)
    }

    static FAKE_RESOLVE_VTBL: crate::com::UnknownVtbl = crate::com::UnknownVtbl {
        query_interface: Some(fake_resolve_qi),
        add_ref: Some(fake_resolve_add_ref),
        release: Some(fake_resolve_release),
    };

    fn fake_resolve_tex(
        lock_ptr: *const Mutex<ResolveCache>,
    ) -> Box<FakeResolveTex> {
        Box::new(FakeResolveTex {
            vtbl: &FAKE_RESOLVE_VTBL,
            refs: AtomicU32::new(1),
            lock_ptr,
            released_while_locked: core::sync::atomic::AtomicBool::new(false),
        })
    }

    fn as_tex_ptr(obj: &FakeResolveTex) -> ComPtr<crate::com::D3d11Texture2D> {
        // SAFETY: `obj` begins with a valid UnknownVtbl and starts with refcount 1.
        unsafe {
            ComPtr::<crate::com::D3d11Texture2D>::from_raw(obj as *const FakeResolveTex as *mut c_void)
        }
        .unwrap()
    }

    #[test]
    fn resolve_cache_key_match_cap_eviction_and_purge() {
        let fmt = winapi::DXGI_FORMAT_B8G8R8A8_UNORM;
        let mut cache = ResolveCache::new();
        for i in 0..RESOLVE_CACHE_CAP {
            let evicted = cache.push_with_cap(
                ResolveEntry {
                    dev: 1,
                    width: 100 + i as u32,
                    height: 100,
                    format: fmt,
                    tex: i + 1,
                },
                RESOLVE_CACHE_CAP,
            );
            assert!(evicted.is_none());
        }
        assert_eq!(cache.find(1, 100, 100, fmt), Some(1));
        assert_eq!(cache.find(2, 100, 100, fmt), None);
        assert_eq!(cache.find(1, 100, 101, fmt), None);
        assert_eq!(
            cache.find(1, 100, 100, winapi::DXGI_FORMAT_R8G8B8A8_UNORM),
            None
        );
        // Pushing beyond cap FIFO-evicts the oldest entry (100x100, tex=1).
        let evicted = cache
            .push_with_cap(
                ResolveEntry {
                    dev: 2,
                    width: 200,
                    height: 200,
                    format: fmt,
                    tex: 99,
                },
                RESOLVE_CACHE_CAP,
            )
            .unwrap();
        assert_eq!(evicted.tex, 1);
        assert_eq!(cache.find(1, 100, 100, fmt), None);
        assert_eq!(cache.find(2, 200, 200, fmt), Some(99));

        // Purging dev 1 removes only dev 1 entries and preserves dev 2.
        let dropped = cache.drain_device(1);
        assert_eq!(dropped.len(), RESOLVE_CACHE_CAP - 1);
        assert_eq!(cache.entries.len(), 1);
        assert_eq!(cache.find(2, 200, 200, fmt), Some(99));
    }

    #[test]
    fn resolve_cache_race_dedup_evicts_and_releases_outside_lock() {
        let cache = Mutex::new(ResolveCache::new());
        let lock_ptr = &cache as *const Mutex<ResolveCache>;
        let fmt = winapi::DXGI_FORMAT_B8G8R8A8_UNORM;

        // First insert caches tex0 (caller + cache => refs=2).
        let tex0 = fake_resolve_tex(lock_ptr);
        let held0 = cache_insert_or_reuse(&cache, 10, 64, 64, fmt, as_tex_ptr(&tex0)).unwrap();
        assert_eq!(tex0.refs.load(Ordering::SeqCst), 2);

        // Racing insert for same key returns AddRef'd tex0 (refs=3) and drops
        // redundant allocation outside the lock (refs=0, released_while_locked=false).
        let redundant = fake_resolve_tex(lock_ptr);
        let held0_dup =
            cache_insert_or_reuse(&cache, 10, 64, 64, fmt, as_tex_ptr(&redundant)).unwrap();
        assert_eq!(held0_dup.raw(), held0.raw());
        assert_eq!(tex0.refs.load(Ordering::SeqCst), 3);
        assert_eq!(redundant.refs.load(Ordering::SeqCst), 0);
        assert!(!redundant.released_while_locked.load(Ordering::SeqCst));
        drop(held0_dup);
        drop(held0);
        assert_eq!(tex0.refs.load(Ordering::SeqCst), 1); // owned by cache

        // Fill up to cap with dev 20 entries so next insert evicts tex0 outside lock.
        let mut others = Vec::new();
        for i in 0..RESOLVE_CACHE_CAP {
            let t = fake_resolve_tex(lock_ptr);
            let h = cache_insert_or_reuse(&cache, 20, 128 + i as u32, 64, fmt, as_tex_ptr(&t))
                .unwrap();
            drop(h);
            assert_eq!(t.refs.load(Ordering::SeqCst), 1);
            others.push(t);
        }
        assert_eq!(tex0.refs.load(Ordering::SeqCst), 0);
        assert!(!tex0.released_while_locked.load(Ordering::SeqCst));

        // Purging dev 20 releases all remaining cached textures outside lock.
        purge_resolve_from(&cache, 20);
        for t in &others {
            assert_eq!(t.refs.load(Ordering::SeqCst), 0);
            assert!(!t.released_while_locked.load(Ordering::SeqCst));
        }
    }

    #[test]
    fn retire_queue_push_caps_at_limit() {
        let mut q = RetireQueue::new();
        for i in 0..RETIRE_CAP {
            assert!(q.push(0x1000, i as tr::D3DKMT_HANDLE + 1));
        }
        assert_eq!(q.entries.len(), RETIRE_CAP);
        assert!(!q.push(0x1000, 1));
        assert_eq!(q.entries.len(), RETIRE_CAP);
    }
}
