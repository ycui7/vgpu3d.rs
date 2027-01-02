//! Shared-texture format tables (`npt_shared_texture.c`), consumed by the
//! Triton D3D11/D3D12 C files (`tritonDxgi.c`, `tritonResource.c`,
//! `tritonKm.c`).

use crate::tr_log;
use crate::winapi;

// virgl_formats from `virtio-gpu/virgl_hw.h`.
const VIRGL_FORMAT_B8G8R8A8_UNORM: u32 = 1;
const VIRGL_FORMAT_B8G8R8X8_UNORM: u32 = 2;
const VIRGL_FORMAT_B5G5R5A1_UNORM: u32 = 5;
const VIRGL_FORMAT_B4G4R4A4_UNORM: u32 = 6;
const VIRGL_FORMAT_B5G6R5_UNORM: u32 = 7;
const VIRGL_FORMAT_R10G10B10A2_UNORM: u32 = 8;
const VIRGL_FORMAT_A8_UNORM: u32 = 10;
const VIRGL_FORMAT_R8_UNORM: u32 = 64;
const VIRGL_FORMAT_R8G8B8A8_UNORM: u32 = 67;
const VIRGL_FORMAT_R16G16B16A16_FLOAT: u32 = 94;

#[no_mangle]
pub extern "C" fn npt_shared_texture_host_format(dxgi_format: u32) -> u32 {
    match dxgi_format {
        winapi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB | winapi::DXGI_FORMAT_R8G8B8A8_TYPELESS => {
            winapi::DXGI_FORMAT_R8G8B8A8_UNORM
        }
        winapi::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB | winapi::DXGI_FORMAT_B8G8R8A8_TYPELESS => {
            winapi::DXGI_FORMAT_B8G8R8A8_UNORM
        }
        _ => dxgi_format,
    }
}

#[no_mangle]
pub extern "C" fn npt_shared_texture_virgl_format(dxgi_format: u32) -> u32 {
    match dxgi_format {
        winapi::DXGI_FORMAT_B8G8R8A8_UNORM => VIRGL_FORMAT_B8G8R8A8_UNORM,
        winapi::DXGI_FORMAT_B8G8R8X8_UNORM => VIRGL_FORMAT_B8G8R8X8_UNORM,
        winapi::DXGI_FORMAT_R8G8B8A8_UNORM => VIRGL_FORMAT_R8G8B8A8_UNORM,
        winapi::DXGI_FORMAT_R10G10B10A2_UNORM
        | winapi::DXGI_FORMAT_R10G10B10A2_TYPELESS => VIRGL_FORMAT_R10G10B10A2_UNORM,
        winapi::DXGI_FORMAT_A8_UNORM => VIRGL_FORMAT_A8_UNORM,
        winapi::DXGI_FORMAT_R8_UNORM => VIRGL_FORMAT_R8_UNORM,
        winapi::DXGI_FORMAT_R16G16B16A16_FLOAT
        | winapi::DXGI_FORMAT_R16G16B16A16_TYPELESS => VIRGL_FORMAT_R16G16B16A16_FLOAT,
        _ => {
            tr_log!(
                "vgpu: shared texture: unmapped DXGI format {}, assuming BGRA8",
                dxgi_format
            );
            VIRGL_FORMAT_B8G8R8A8_UNORM
        }
    }
}

#[no_mangle]
pub extern "C" fn npt_shared_texture_virgl_copy_format(dxgi_format: u32) -> u32 {
    match dxgi_format {
        winapi::DXGI_FORMAT_B8G8R8A8_UNORM
        | winapi::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
        | winapi::DXGI_FORMAT_B8G8R8A8_TYPELESS => VIRGL_FORMAT_B8G8R8A8_UNORM,
        winapi::DXGI_FORMAT_B8G8R8X8_UNORM
        | winapi::DXGI_FORMAT_B8G8R8X8_UNORM_SRGB
        | winapi::DXGI_FORMAT_B8G8R8X8_TYPELESS => VIRGL_FORMAT_B8G8R8X8_UNORM,
        winapi::DXGI_FORMAT_R8G8B8A8_UNORM
        | winapi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        | winapi::DXGI_FORMAT_R8G8B8A8_TYPELESS => VIRGL_FORMAT_R8G8B8A8_UNORM,
        winapi::DXGI_FORMAT_R10G10B10A2_UNORM
        | winapi::DXGI_FORMAT_R10G10B10A2_TYPELESS => VIRGL_FORMAT_R10G10B10A2_UNORM,
        winapi::DXGI_FORMAT_R16G16B16A16_FLOAT
        | winapi::DXGI_FORMAT_R16G16B16A16_TYPELESS => VIRGL_FORMAT_R16G16B16A16_FLOAT,
        winapi::DXGI_FORMAT_B5G6R5_UNORM => VIRGL_FORMAT_B5G6R5_UNORM,
        winapi::DXGI_FORMAT_B5G5R5A1_UNORM => VIRGL_FORMAT_B5G5R5A1_UNORM,
        winapi::DXGI_FORMAT_B4G4R4A4_UNORM => VIRGL_FORMAT_B4G4R4A4_UNORM,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_format_maps_hdr_game_swapchain_formats() {
        assert_eq!(
            npt_shared_texture_virgl_format(winapi::DXGI_FORMAT_R10G10B10A2_UNORM),
            VIRGL_FORMAT_R10G10B10A2_UNORM
        );
        assert_eq!(
            npt_shared_texture_virgl_format(winapi::DXGI_FORMAT_R10G10B10A2_TYPELESS),
            VIRGL_FORMAT_R10G10B10A2_UNORM
        );
        assert_eq!(
            npt_shared_texture_virgl_format(winapi::DXGI_FORMAT_R16G16B16A16_FLOAT),
            VIRGL_FORMAT_R16G16B16A16_FLOAT
        );
        assert_eq!(
            npt_shared_texture_virgl_format(winapi::DXGI_FORMAT_R16G16B16A16_TYPELESS),
            VIRGL_FORMAT_R16G16B16A16_FLOAT
        );
        assert_eq!(
            npt_shared_texture_virgl_format(winapi::DXGI_FORMAT_R10G10B10A2_UNORM),
            npt_shared_texture_virgl_copy_format(winapi::DXGI_FORMAT_R10G10B10A2_UNORM)
        );
        assert_eq!(
            npt_shared_texture_virgl_format(winapi::DXGI_FORMAT_R16G16B16A16_FLOAT),
            npt_shared_texture_virgl_copy_format(winapi::DXGI_FORMAT_R16G16B16A16_FLOAT)
        );
    }
}
