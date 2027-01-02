//! Single process-wide configuration loaded once from the registry and
//! environment.
//!
//! Replaces the scattered per-module `OnceLock`s / registry reads for
//! `Scanout`, `BltPipeline`, `BltEarlyFlush`, `BltHysteresis`,
//! `BltPersistentMap`, `BltAvx2`, `BltNtStore`, `FbAsync`, `FbEventWait`,
//! `LinearBackbuffer`, `TearCheck`, `Stats`, `BltDescCache` and
//! `VGPU_STATS_EVERY`. The registry value names, defaults, clamps and ODS log
//! lines are unchanged; the active overrides are logged from `load`.

use std::sync::OnceLock;

#[cfg(target_os = "windows")]
use crate::tr_log;

/// Max blt pipeline depth (`VGPU_BLT_STAGING_RING - 1` = 3 - 1).
pub const BLT_PIPELINE_MAX: u32 = 2;
/// Default statistical log interval in frames.
pub const STATS_EVERY_DEFAULT: u32 = 600;
/// Default for `BltNtStore` non-temporal destination stores. Kept off until
/// A/B on the KVM guest shows a win over ordinary AVX2 stores.
pub const BLT_NT_STORE_DEFAULT: bool = false;
/// Default for `BltDirtyRects` dirty-rect partial blts (#6). Kept off until
/// A/B + visual gates on the KVM guest prove it wins.
pub const BLT_DIRTY_RECTS_DEFAULT: bool = false;
/// Default for `FbDirtyUnion` queued-tail dirty-rect coalescing (#7). Kept off
/// until A/B on the KVM guest proves it wins.
pub const FB_DIRTY_UNION_DEFAULT: bool = false;
/// Default for `Stats` timing-only QPCs and `vgpu_blt_stats` (#11). On keeps
/// the historical ODS stats output; `Stats=0` / `VGPU_STATS=0` skips them.
pub const STATS_DEFAULT: bool = true;
/// Default for `BltDescCache` per-resource `D3D11_TEXTURE2D_DESC` cache (#9).
/// Safe because entries are dropped with the owning `TRITON_RESOURCE` and the
/// cached descriptor is shape-checked before use.
pub const BLT_DESC_CACHE_DEFAULT: bool = true;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VgpuConfig {
    /// `Scanout` (REG_SZ) == "blob", or the initial RDP remote-session default.
    pub scanout_blob: bool,
    /// Explicit `Scanout` registry override (`Some(true)` for `"blob"`, `Some(false)`
    /// for any other non-empty string, `None` when unset so remote-session transitions
    /// can re-evaluate `SM_REMOTESESSION` dynamically without restarting `dwm.exe`).
    pub scanout_override: Option<bool>,
    /// `BltPipeline` (REG_DWORD, default 2), clamped to 0..=2.
    pub blt_pipeline: u32,
    /// `BltEarlyFlush` (REG_DWORD, default 1).
    pub blt_early_flush: bool,
    /// `BltHysteresis` (REG_DWORD, default 0): decay the blt fast-frame run by
    /// 2 on one slow frame (hard reset only after >250 ms idle) instead of
    /// resetting to zero.  The warmup stays 8 and a slow current present is
    /// never pipelined. 0 is the pre-9128 conservative gate.
    pub blt_hysteresis: bool,
    /// `BltPersistentMap` (REG_DWORD, default 1).
    pub blt_persistent_map: bool,
    /// `BltAvx2` (REG_DWORD, default 1).
    pub blt_avx2: bool,
    /// `BltNtStore` (REG_DWORD) / `VGPU_BLT_NT_STORE`: non-temporal stores for
    /// large (>= 1 MiB) blt copies/swizzles. Default off pending A/B.
    pub blt_nt_store: bool,
    /// `FbAsync` (REG_DWORD, default 1).
    pub fb_async: bool,
    /// `FbEventWait` (REG_DWORD, default 1): the fb_worker waits on a fence
    /// `SetEventOnCompletion` auto-reset event instead of polling with a
    /// 200 us waitable timer. 0 (or any failure) uses the timer loop.
    pub fb_event_wait: bool,
    /// `LinearBackbuffer` (REG_DWORD): `Some(on)` forced, `None` = probe.
    pub linear_backbuffer: Option<bool>,
    /// `TearCheck` (REG_DWORD, default 0).
    pub tear_check: bool,
    /// `VGPU_STATS_EVERY` (> 1, default 600).
    pub stats_every: u32,
    /// `WsiShared` (REG_DWORD, default 1) or `VGPU_WSI_SHARED`: Vulkan WSI
    /// shared-back-buffer present path. `false` makes the UMD refuse to hand
    /// out shared back-buffer handles, so Venus falls back to the CPU upload
    /// path (pre-P4 behaviour).
    pub wsi_shared: bool,
    /// `BltDirtyRects` (REG_DWORD) / `VGPU_BLT_DIRTY_RECTS`: dirty-rect
    /// partial blts with a 3-frame buffer-age union in `vgpuBltSource`.
    /// Off = full-frame blts (pre-9129). Falls back to full-frame when the
    /// present carries no rects, on resize, or when the dirty area exceeds
    /// 60 % of the frame.
    pub blt_dirty_rects: bool,
    /// `FbDirtyUnion` (REG_DWORD) / `VGPU_FB_DIRTY_UNION`: coalesce the
    /// unstarted tail job in `fb_async_present` with the new dirty rect's
    /// union bounding box instead of waiting for a free ring slot.
    pub fb_dirty_union: bool,
    /// `Stats` (REG_DWORD, default 1) / `VGPU_STATS`: collect the timing-only
    /// blt QPCs and call `vgpu_blt_stats`. Off skips the 4 extra QPCs and the
    /// stats mutex per present (the first QPC for fast-run pipelining stays).
    pub stats: bool,
    /// `BltDescCache` (REG_DWORD, default 1) / `VGPU_BLT_DESC_CACHE`: cache
    /// the queried `D3D11_TEXTURE2D_DESC` per present resource in `fb.rs` /
    /// `blt.rs` instead of a QueryInterface + GetDesc + Release every frame.
    pub blt_desc_cache: bool,
}

impl VgpuConfig {
    /// Built-in defaults matching an empty registry and environment.
    pub const fn defaults() -> Self {
        Self {
            scanout_blob: false,
            scanout_override: None,
            blt_pipeline: 2,
            blt_early_flush: true,
            blt_hysteresis: false,
            blt_persistent_map: true,
            blt_avx2: true,
            blt_nt_store: BLT_NT_STORE_DEFAULT,
            fb_async: true,
            fb_event_wait: true,
            linear_backbuffer: None,
            tear_check: false,
            stats_every: STATS_EVERY_DEFAULT,
            wsi_shared: true,
            blt_dirty_rects: BLT_DIRTY_RECTS_DEFAULT,
            fb_dirty_union: FB_DIRTY_UNION_DEFAULT,
            stats: STATS_DEFAULT,
            blt_desc_cache: BLT_DESC_CACHE_DEFAULT,
        }
    }

    /// Clamps the raw `BltPipeline` REG_DWORD to the staging ring depth.
    pub fn clamp_blt_pipeline(raw: u32) -> u32 {
        let depth = raw as i32;
        if depth < 0 {
            0
        } else if depth > BLT_PIPELINE_MAX as i32 {
            BLT_PIPELINE_MAX
        } else {
            depth as u32
        }
    }

    /// `VGPU_STATS_EVERY` must be > 1, else the 600-frame default applies.
    pub fn clamp_stats_every(raw: Option<i32>) -> u32 {
        match raw {
            Some(n) if n > 1 => n as u32,
            _ => STATS_EVERY_DEFAULT,
        }
    }

    /// Builds the config from raw registry/environment values, applying the
    /// same clamping rules the per-module loaders used.
    #[allow(clippy::too_many_arguments)]
    pub fn from_raw(
        scanout_blob: bool,
        blt_pipeline_raw: u32,
        blt_early_flush: bool,
        blt_hysteresis: bool,
        blt_persistent_map: bool,
        blt_avx2: bool,
        blt_nt_store: bool,
        fb_async: bool,
        fb_event_wait: bool,
        linear_backbuffer: Option<bool>,
        tear_check: bool,
        stats_every_raw: Option<i32>,
        wsi_shared: bool,
        blt_dirty_rects: bool,
        fb_dirty_union: bool,
        stats: bool,
        blt_desc_cache: bool,
    ) -> Self {
        Self {
            scanout_blob,
            scanout_override: None,
            blt_pipeline: Self::clamp_blt_pipeline(blt_pipeline_raw),
            blt_early_flush,
            blt_hysteresis,
            blt_persistent_map,
            blt_avx2,
            blt_nt_store,
            fb_async,
            fb_event_wait,
            linear_backbuffer,
            tear_check,
            stats_every: Self::clamp_stats_every(stats_every_raw),
            wsi_shared,
            blt_dirty_rects,
            fb_dirty_union,
            stats,
            blt_desc_cache,
        }
    }

    /// Attach an explicit `Scanout` registry override (`None` = auto per session).
    pub const fn with_scanout_override(mut self, scanout_override: Option<bool>) -> Self {
        self.scanout_override = scanout_override;
        self
    }

    /// Resolve effective blob-scanout mode for the current session state.
    pub const fn resolve_scanout_blob(&self, remote_session: bool) -> bool {
        match self.scanout_override {
            Some(explicit) => explicit,
            None => remote_session || self.scanout_blob,
        }
    }
}

#[cfg(target_os = "windows")]
fn is_remote_session() -> bool {
    use crate::winapi;
    // SAFETY: GetSystemMetrics takes an index constant and has no pointer
    // preconditions.
    unsafe { winapi::GetSystemMetrics(winapi::SM_REMOTESESSION) != 0 }
}

#[cfg(not(target_os = "windows"))]
fn is_remote_session() -> bool {
    false
}

/// Effective blob-scanout state for the current process and session.
/// Re-checks `SM_REMOTESESSION` when `HKLM\SOFTWARE\vgpu\Scanout` is unset so
/// an existing console `dwm.exe` seamlessly switches to blob scanout when an
/// RDP client takes over Session 1.
pub fn effective_scanout_blob() -> bool {
    config().resolve_scanout_blob(is_remote_session())
}

static CONFIG: OnceLock<VgpuConfig> = OnceLock::new();

/// The process-wide configuration; loaded once and logged on first access.
pub fn config() -> &'static VgpuConfig {
    CONFIG.get_or_init(load)
}

#[cfg(target_os = "windows")]
fn load() -> VgpuConfig {
    use crate::os;

    let scanout_override = os::reg_sz::<16>(c"Scanout")
        .map(|s| s.as_str().is_some_and(|v| v.eq_ignore_ascii_case("blob")));
    // Remote sessions (RDP/IddCx) capture DWM primaries directly and never
    // invoke VioGpuVidPN framebuffer present, so default to blob scanout.
    let scanout_blob = scanout_override.unwrap_or_else(is_remote_session);
    let blt_pipeline_raw = os::reg_dword(c"BltPipeline", 2);
    let blt_early_flush = os::reg_dword(c"BltEarlyFlush", 1) != 0;
    let blt_hysteresis = os::reg_dword(c"BltHysteresis", 0) != 0;
    let blt_persistent_map = os::reg_dword(c"BltPersistentMap", 1) != 0;
    let blt_avx2 = os::reg_dword(c"BltAvx2", 1) != 0;
    // Non-empty VGPU_BLT_NT_STORE wins over the registry value; anything whose
    // first byte is not '0' means on (same precedence style as WsiShared).
    let blt_nt_store = match os::getenv_a::<16>(c"VGPU_BLT_NT_STORE") {
        Some(s) => s
            .as_bytes()
            .first()
            .is_some_and(|&b| b != b'0'),
        None => os::reg_dword(c"BltNtStore", u32::from(BLT_NT_STORE_DEFAULT)) != 0,
    };
    let fb_async = os::reg_dword(c"FbAsync", 1) != 0;
    let fb_event_wait = os::reg_dword(c"FbEventWait", 1) != 0;
    let linear_backbuffer = os::reg_dword_opt(c"LinearBackbuffer").map(|v| v != 0);
    let tear_check = os::reg_dword(c"TearCheck", 0) != 0;
    let stats_every_raw = os::getenv_a::<64>(c"VGPU_STATS_EVERY")
        .and_then(|s| s.as_str().and_then(|v| v.trim().parse::<i32>().ok()));
    // Same precedence as Venus: a non-empty VGPU_WSI_SHARED wins over the
    // registry value; anything whose first byte is not '0' means on.
    let wsi_shared = match os::getenv_a::<16>(c"VGPU_WSI_SHARED") {
        Some(s) => s
            .as_bytes()
            .first()
            .is_some_and(|&b| b != b'0'),
        None => os::reg_dword(c"WsiShared", 1) != 0,
    };
    let blt_dirty_rects = match os::getenv_a::<16>(c"VGPU_BLT_DIRTY_RECTS") {
        Some(s) => s
            .as_bytes()
            .first()
            .is_some_and(|&b| b != b'0'),
        None => os::reg_dword(c"BltDirtyRects", u32::from(BLT_DIRTY_RECTS_DEFAULT)) != 0,
    };
    let fb_dirty_union = match os::getenv_a::<16>(c"VGPU_FB_DIRTY_UNION") {
        Some(s) => s
            .as_bytes()
            .first()
            .is_some_and(|&b| b != b'0'),
        None => os::reg_dword(c"FbDirtyUnion", u32::from(FB_DIRTY_UNION_DEFAULT)) != 0,
    };
    let stats = match os::getenv_a::<16>(c"VGPU_STATS") {
        Some(s) => s
            .as_bytes()
            .first()
            .is_some_and(|&b| b != b'0'),
        None => os::reg_dword(c"Stats", u32::from(STATS_DEFAULT)) != 0,
    };
    let blt_desc_cache = match os::getenv_a::<16>(c"VGPU_BLT_DESC_CACHE") {
        Some(s) => s
            .as_bytes()
            .first()
            .is_some_and(|&b| b != b'0'),
        None => os::reg_dword(c"BltDescCache", u32::from(BLT_DESC_CACHE_DEFAULT)) != 0,
    };

    let cfg = VgpuConfig::from_raw(
        scanout_blob,
        blt_pipeline_raw,
        blt_early_flush,
        blt_hysteresis,
        blt_persistent_map,
        blt_avx2,
        blt_nt_store,
        fb_async,
        fb_event_wait,
        linear_backbuffer,
        tear_check,
        stats_every_raw,
        wsi_shared,
        blt_dirty_rects,
        fb_dirty_union,
        stats,
        blt_desc_cache,
    )
    .with_scanout_override(scanout_override);

    tr_log!(
        "vgpu: scanout mode {}",
        if cfg.scanout_blob { "blob (GPU)" } else { "framebuffer copy" }
    );
    tr_log!("vgpu: blt presents pipelined depth {}", cfg.blt_pipeline);
    tr_log!(
        "vgpu: blt early flush {}",
        if cfg.blt_early_flush { "on" } else { "off" }
    );
    tr_log!(
        "vgpu: blt pipeline hysteresis {}",
        if cfg.blt_hysteresis { "on" } else { "off (legacy reset)" }
    );
    tr_log!(
        "vgpu: blt persistent map {}",
        if cfg.blt_persistent_map { "on" } else { "off" }
    );
    tr_log!(
        "vgpu: blt NT stores {}",
        if cfg.blt_nt_store { "on" } else { "off" }
    );
    if let Some(on) = cfg.linear_backbuffer {
        tr_log!(
            "vgpu: linear backbuffer forced {}",
            if on { "on" } else { "off" }
        );
    }
    tr_log!(
        "vgpu: fb event wait {}",
        if cfg.fb_event_wait { "on" } else { "off (timer loop)" }
    );
    tr_log!(
        "vgpu: WSI shared back buffers {}",
        if cfg.wsi_shared { "on" } else { "off (CPU upload path)" }
    );
    tr_log!(
        "vgpu: blt dirty rects {}",
        if cfg.blt_dirty_rects { "on" } else { "off (full frame)" }
    );
    tr_log!(
        "vgpu: fb dirty union {}",
        if cfg.fb_dirty_union { "on" } else { "off" }
    );
    tr_log!(
        "vgpu: stats {}",
        if cfg.stats { "on" } else { "off (timing skipped)" }
    );
    tr_log!(
        "vgpu: blt desc cache {}",
        if cfg.blt_desc_cache { "on" } else { "off" }
    );
    cfg
}

#[cfg(not(target_os = "windows"))]
fn load() -> VgpuConfig {
    VgpuConfig::defaults()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blt_pipeline_clamps_to_staging_ring_depth() {
        assert_eq!(VgpuConfig::clamp_blt_pipeline(0), 0);
        assert_eq!(VgpuConfig::clamp_blt_pipeline(1), 1);
        assert_eq!(VgpuConfig::clamp_blt_pipeline(2), 2);
        assert_eq!(VgpuConfig::clamp_blt_pipeline(3), 2);
        assert_eq!(VgpuConfig::clamp_blt_pipeline(100), 2);
        // A negative REG_DWORD (seen as i32) clamps to 0 like the old loader.
        assert_eq!(VgpuConfig::clamp_blt_pipeline(0xFFFF_FFFF), 0);
    }

    #[test]
    fn stats_every_clamps_to_default() {
        assert_eq!(VgpuConfig::clamp_stats_every(None), 600);
        assert_eq!(VgpuConfig::clamp_stats_every(Some(0)), 600);
        assert_eq!(VgpuConfig::clamp_stats_every(Some(1)), 600);
        assert_eq!(VgpuConfig::clamp_stats_every(Some(-7)), 600);
        assert_eq!(VgpuConfig::clamp_stats_every(Some(2)), 2);
        assert_eq!(VgpuConfig::clamp_stats_every(Some(1000)), 1000);
    }

    #[test]
    fn from_raw_applies_clamps_and_preserves_fields() {
        let c = VgpuConfig::from_raw(
            true,
            9,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            Some(true),
            true,
            Some(1),
            false,
            true,
            false,
            false,
            true,
        );
        assert_eq!(c.blt_pipeline, 2);
        assert_eq!(c.stats_every, 600);
        assert!(c.scanout_blob && c.tear_check);
        assert!(
            !c.blt_early_flush
                && !c.blt_hysteresis
                && !c.blt_persistent_map
                && !c.blt_avx2
                && !c.blt_nt_store
                && !c.fb_async
                && !c.fb_event_wait
        );
        assert_eq!(c.linear_backbuffer, Some(true));
        assert!(!c.wsi_shared);
        assert!(c.blt_dirty_rects);
        assert!(!c.fb_dirty_union);
        assert!(!c.stats);
        assert!(c.blt_desc_cache);
        let d = VgpuConfig::from_raw(
            false,
            2,
            true,
            false,
            true,
            true,
            false,
            true,
            true,
            None,
            false,
            None,
            true,
            BLT_DIRTY_RECTS_DEFAULT,
            FB_DIRTY_UNION_DEFAULT,
            STATS_DEFAULT,
            BLT_DESC_CACHE_DEFAULT,
        );
        assert_eq!(d, VgpuConfig::defaults());
    }

    #[test]
    fn defaults_match_documented_knobs() {
        let d = VgpuConfig::defaults();
        assert!(!d.scanout_blob);
        assert_eq!(d.blt_pipeline, 2);
        assert!(d.blt_early_flush);
        assert!(!d.blt_hysteresis);
        assert!(d.blt_persistent_map);
        assert!(d.blt_avx2);
        assert_eq!(d.blt_nt_store, BLT_NT_STORE_DEFAULT);
        assert!(d.fb_async);
        assert!(d.fb_event_wait);
        assert_eq!(d.linear_backbuffer, None);
        assert!(!d.tear_check);
        assert_eq!(d.stats_every, 600);
        assert!(d.wsi_shared);
        assert_eq!(d.blt_dirty_rects, BLT_DIRTY_RECTS_DEFAULT);
        assert_eq!(d.fb_dirty_union, FB_DIRTY_UNION_DEFAULT);
        assert_eq!(d.stats, STATS_DEFAULT);
        assert_eq!(d.blt_desc_cache, BLT_DESC_CACHE_DEFAULT);
    }

    #[test]
    fn config_loads_once() {
        let a = config();
        let b = config();
        assert!(core::ptr::eq(a, b));
        assert_eq!(*a, *b);
    }

    #[test]
    fn scanout_tracks_console_to_rdp_transition_unless_explicitly_overridden() {
        let auto_console = VgpuConfig::defaults();
        assert!(!auto_console.resolve_scanout_blob(false));
        assert!(auto_console.resolve_scanout_blob(true));

        let forced_fb = VgpuConfig::defaults().with_scanout_override(Some(false));
        assert!(!forced_fb.resolve_scanout_blob(false));
        assert!(!forced_fb.resolve_scanout_blob(true));

        let forced_blob = VgpuConfig::defaults().with_scanout_override(Some(true));
        assert!(forced_blob.resolve_scanout_blob(false));
        assert!(forced_blob.resolve_scanout_blob(true));
    }
}
