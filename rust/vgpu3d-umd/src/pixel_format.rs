//! Shared pixel-format classification for readback/swizzle paths.
//!
//! The blt and tear-check paths used to duplicate the RGBA8/BGRA8 format
//! lists; this module is the single lookup table. Lookup is a pure match on
//! the DXGI_FORMAT value (no per-frame cache or allocation needed).

use vgpu3d_abi::triton as tr;

use crate::winapi;

/// Colour layout class of a supported D3D11 swapchain texture format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PixelFormat {
    /// R,G,B,A byte order; readback must swizzle to BGRA.
    Rgba8,
    /// B,G,R,A byte order; ready for the KMD's BGRA scanout.
    Bgra8,
    /// 10-bit RGB + 2-bit A (`DXGI_FORMAT_R10G10B10A2_*`), packed to BGRA8.
    Rgb10A2,
    /// Half-float RGBA (`DXGI_FORMAT_R16G16B16A16_*`), clamped & packed to BGRA8.
    Rgba16F,
    /// Everything else (unsupported by the blt readback path).
    Other,
}

impl PixelFormat {
    /// Classifies a DXGI format once; callers branch on the enum instead of
    /// testing the format lists in hot paths.
    pub(crate) fn classify(f: tr::DXGI_FORMAT) -> Self {
        if is_rgba8(f) {
            Self::Rgba8
        } else if is_bgra8(f) {
            Self::Bgra8
        } else if is_rgb10a2(f) {
            Self::Rgb10A2
        } else if is_rgba16f(f) {
            Self::Rgba16F
        } else {
            Self::Other
        }
    }

    pub(crate) fn is_supported(self) -> bool {
        !matches!(self, Self::Other)
    }

    pub(crate) fn needs_swizzle(self) -> bool {
        matches!(self, Self::Rgba8)
    }

    pub(crate) fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgba16F => 8,
            _ => 4,
        }
    }
}

pub(crate) fn is_rgba8(f: tr::DXGI_FORMAT) -> bool {
    f == winapi::DXGI_FORMAT_R8G8B8A8_UNORM
        || f == winapi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        || f == winapi::DXGI_FORMAT_R8G8B8A8_TYPELESS
}

pub(crate) fn is_bgra8(f: tr::DXGI_FORMAT) -> bool {
    f == winapi::DXGI_FORMAT_B8G8R8A8_UNORM
        || f == winapi::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
        || f == winapi::DXGI_FORMAT_B8G8R8A8_TYPELESS
        || f == winapi::DXGI_FORMAT_B8G8R8X8_UNORM
        || f == winapi::DXGI_FORMAT_B8G8R8X8_UNORM_SRGB
        || f == winapi::DXGI_FORMAT_B8G8R8X8_TYPELESS
}

pub(crate) fn is_rgb10a2(f: tr::DXGI_FORMAT) -> bool {
    f == winapi::DXGI_FORMAT_R10G10B10A2_UNORM || f == winapi::DXGI_FORMAT_R10G10B10A2_TYPELESS
}

pub(crate) fn is_rgba16f(f: tr::DXGI_FORMAT) -> bool {
    f == winapi::DXGI_FORMAT_R16G16B16A16_FLOAT || f == winapi::DXGI_FORMAT_R16G16B16A16_TYPELESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_classification_is_exhaustive_over_blt_formats() {
        assert_eq!(
            PixelFormat::classify(winapi::DXGI_FORMAT_R8G8B8A8_UNORM),
            PixelFormat::Rgba8
        );
        assert_eq!(
            PixelFormat::classify(winapi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB),
            PixelFormat::Rgba8
        );
        assert_eq!(
            PixelFormat::classify(winapi::DXGI_FORMAT_R8G8B8A8_TYPELESS),
            PixelFormat::Rgba8
        );
        for f in [
            winapi::DXGI_FORMAT_B8G8R8A8_UNORM,
            winapi::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
            winapi::DXGI_FORMAT_B8G8R8A8_TYPELESS,
            winapi::DXGI_FORMAT_B8G8R8X8_UNORM,
            winapi::DXGI_FORMAT_B8G8R8X8_UNORM_SRGB,
            winapi::DXGI_FORMAT_B8G8R8X8_TYPELESS,
        ] {
            assert_eq!(PixelFormat::classify(f), PixelFormat::Bgra8);
        }
        for f in [
            winapi::DXGI_FORMAT_R10G10B10A2_UNORM,
            winapi::DXGI_FORMAT_R10G10B10A2_TYPELESS,
        ] {
            assert_eq!(PixelFormat::classify(f), PixelFormat::Rgb10A2);
        }
        for f in [
            winapi::DXGI_FORMAT_R16G16B16A16_FLOAT,
            winapi::DXGI_FORMAT_R16G16B16A16_TYPELESS,
        ] {
            assert_eq!(PixelFormat::classify(f), PixelFormat::Rgba16F);
        }
        for f in [winapi::DXGI_FORMAT_A8_UNORM, 0] {
            assert_eq!(PixelFormat::classify(f), PixelFormat::Other);
        }
    }

    #[test]
    fn swizzle_only_for_rgba() {
        assert!(PixelFormat::Rgba8.needs_swizzle());
        assert!(PixelFormat::Rgba8.is_supported());
        assert_eq!(PixelFormat::Rgba8.bytes_per_pixel(), 4);
        assert!(!PixelFormat::Bgra8.needs_swizzle());
        assert!(PixelFormat::Bgra8.is_supported());
        assert_eq!(PixelFormat::Bgra8.bytes_per_pixel(), 4);
        assert!(!PixelFormat::Rgb10A2.needs_swizzle());
        assert!(PixelFormat::Rgb10A2.is_supported());
        assert_eq!(PixelFormat::Rgb10A2.bytes_per_pixel(), 4);
        assert!(!PixelFormat::Rgba16F.needs_swizzle());
        assert!(PixelFormat::Rgba16F.is_supported());
        assert_eq!(PixelFormat::Rgba16F.bytes_per_pixel(), 8);
        assert!(!PixelFormat::Other.needs_swizzle());
        assert!(!PixelFormat::Other.is_supported());
    }
}
