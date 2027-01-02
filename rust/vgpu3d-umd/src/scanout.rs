//! Scanout mode selection: `HKLM\SOFTWARE\vgpu Scanout` (REG_SZ) `"blob"`
//! leaves scanout primaries to the KMD's blob scanout (SET_SCANOUT_BLOB of the
//! shared dma-buf, no CPU copy); anything else or missing uses the 2D
//! framebuffer copy. Read once per process through `crate::config`.
//!
//! Port of `vgpu_blob_scanout` / `vgpuBlobScanout` from `vgpu_triton_backend.c`.

use crate::config;

pub fn blob_scanout() -> bool {
    config::effective_scanout_blob()
}

/// For tritonResource.c / tritonDxgi.c: whether scanout primaries must hold the
/// frame themselves.
#[no_mangle]
pub unsafe extern "C" fn vgpuBlobScanout() -> i32 {
    if blob_scanout() {
        1
    } else {
        0
    }
}
