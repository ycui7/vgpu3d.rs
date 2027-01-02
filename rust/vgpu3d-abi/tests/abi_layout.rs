//! Mirror of `tests/abi_layout_test.c` on the Rust side.
//!
//! Sizes and offsets must match the C asserts exactly. The bindgen-generated
//! const assertions in `src/*.rs` already cover every field; this test keeps the
//! hand-written parity list visible and also checks the ioctl encoding and the
//! `VIOGPU_CREATE_ALLOCATION_EXCHANGE_EX` cookie layout.

use core::mem::{offset_of, size_of};
use std::path::Path;
use vgpu3d_abi::*;

/// Normalize a header for the drift check: strip `//` comments and collapse
/// whitespace, and treat `__inline` as `inline`. The KMD header and the Mesa
/// header legitimately differ only in those spellings/comments.
fn normalize_header(text: &str) -> String {
    let mut out = String::new();
    for line in text.lines() {
        let code = match line.find("//") {
            Some(i) => &line[..i],
            None => line,
        };
        let code = code.replace("__inline", "inline");
        let tokens: Vec<&str> = code.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        out.push_str(&tokens.join(" "));
        out.push('\n');
    }
    out
}

#[test]
fn kmd_and_mesa_headers_are_in_sync() {
    // The single generated `wddm_hw.rs` is bound from the Mesa header, while
    // the KMD header in this repo (`viogpum.h`) must describe the same ABI.
    // `build/bindgen_abi.sh` diffs the two bindgen outputs; this test catches
    // a hand-edited header or a missing regeneration without needing bindgen.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let kmd = root.join("src/kmd3d/viogpu/shared/viogpum.h");
    let mesa = if let Ok(custom) = std::env::var("VGPU_TRITON_SRC") {
        Path::new(&custom).join("src/virtio/virtio-gpu/wddm_hw.h")
    } else {
        let p4 = root.join("out/triton-mesa-p4/src/virtio/virtio-gpu/wddm_hw.h");
        if p4.is_file() {
            p4
        } else {
            root.join("upstream/triton/mesa/src/virtio/virtio-gpu/wddm_hw.h")
        }
    };
    if !mesa.is_file() && std::env::var_os("VGPU_REQUIRE_MESA_SYNC").is_none() {
        eprintln!(
            "skipping kmd_and_mesa_headers_are_in_sync: {} not present (set VGPU_TRITON_SRC or run build/docker/build_all.sh)",
            mesa.display()
        );
        return;
    }
    let a = std::fs::read_to_string(&kmd)
        .unwrap_or_else(|e| panic!("read {}: {e}", kmd.display()));
    let b = std::fs::read_to_string(&mesa)
        .unwrap_or_else(|e| panic!("read {}: {e}", mesa.display()));
    assert_eq!(
        normalize_header(&a),
        normalize_header(&b),
        "viogpum.h and wddm_hw.h drifted; keep the two headers in lockstep"
    );
}

#[test]
fn control_device_abi_matches_c_abi_layout_test() {
    assert_eq!(size_of::<VGPU_GETPARAM>(), 16);
    assert_eq!(offset_of!(VGPU_GETPARAM, value), 8);
    assert_eq!(size_of::<VGPU_GET_CAPSET_INFO>(), 16);
    assert_eq!(size_of::<VGPU_GET_CAPS>(), 16);
    assert_eq!(size_of::<VGPU_CONTEXT_INIT>(), 88);
    assert_eq!(offset_of!(VGPU_CONTEXT_INIT, poll_rings_mask), 8);
    assert_eq!(offset_of!(VGPU_CONTEXT_INIT, debug_name), 16);
    assert_eq!(offset_of!(VGPU_CONTEXT_INIT, ctx_id), 80);
    assert_eq!(size_of::<VGPU_RESOURCE_CREATE_BLOB>(), 32);
    assert_eq!(offset_of!(VGPU_RESOURCE_CREATE_BLOB, blob_id), 8);
    assert_eq!(offset_of!(VGPU_RESOURCE_CREATE_BLOB, size), 16);
    assert_eq!(offset_of!(VGPU_RESOURCE_CREATE_BLOB, cmd_size), 24);
    assert_eq!(offset_of!(VGPU_RESOURCE_CREATE_BLOB, handle), 28);
    assert_eq!(size_of::<VGPU_RESOURCE_CREATE>(), 56);
    assert_eq!(offset_of!(VGPU_RESOURCE_CREATE, size), 40);
    assert_eq!(size_of::<VGPU_RESOURCE_INFO>(), 24);
    assert_eq!(size_of::<VGPU_MAP>(), 24);
    assert_eq!(offset_of!(VGPU_MAP, user_va), 8);
    assert_eq!(size_of::<VGPU_HANDLE>(), 8);
    assert_eq!(size_of::<VGPU_BOX>(), 24);
    assert_eq!(size_of::<VGPU_TRANSFER>(), 48);
    assert_eq!(offset_of!(VGPU_TRANSFER, offset), 16);
    assert_eq!(offset_of!(VGPU_TRANSFER, box_), 24);
    assert_eq!(size_of::<VGPU_EXECBUFFER>(), 24);
    assert_eq!(offset_of!(VGPU_EXECBUFFER, fence_id), 16);
    assert_eq!(size_of::<VGPU_WAIT_FENCE>(), 24);
    assert_eq!(offset_of!(VGPU_WAIT_FENCE, fence_id), 8);
    assert_eq!(size_of::<VGPU_QUERY_FENCE>(), 24);

    assert_eq!(VGPU_ABI_VERSION, 1);
    // FILE_DEVICE_UNKNOWN=0x22, function 0x801, METHOD_BUFFERED, RW.
    assert_eq!(IOCTL_VGPU_GETPARAM, 0x0022E004u32);
    assert_eq!(vgpu_execbuf_total(2, 100), 24 + 8 + 100);
    assert_eq!(VGPU_PARAM_ABI_VERSION, 0x100);
    assert_eq!(VGPU_RING_NONE, 0xFFFF_FFFF);
}

#[test]
fn umd_kmd_exchange_layout_is_pointer_neutral() {
    // UMD-created allocations carry the 64-bit lookup cookie appended after the
    // 204-byte base exchange; both header copies must agree.
    assert_eq!(size_of::<viogpum::VIOGPU_CREATE_ALLOCATION_EXCHANGE>(), 204);
    assert_eq!(size_of::<viogpum::VIOGPU_CREATE_ALLOCATION_EXCHANGE_EX>(), 212);
    assert_eq!(
        offset_of!(viogpum::VIOGPU_CREATE_ALLOCATION_EXCHANGE_EX, LookupCookie),
        204
    );
    assert_eq!(
        size_of::<wddm_hw::VIOGPU_CREATE_ALLOCATION_EXCHANGE_EX>(),
        size_of::<viogpum::VIOGPU_CREATE_ALLOCATION_EXCHANGE_EX>()
    );
    assert_eq!(size_of::<viogpum::VIOGPU_RESOURCE_3D_OPTIONS>(), 40);
    assert_eq!(size_of::<viogpum::VIOGPU_UM_PTR>(), 8);
    assert_eq!(size_of::<wddm_hw::VIOGPU_UM_PTR>(), 8);
    // The blt present packet is packed on both sides.
    assert_eq!(
        size_of::<viogpum::VIOGPU_BLIT_PRESENT>(),
        size_of::<wddm_hw::VIOGPU_BLIT_PRESENT>()
    );
}
