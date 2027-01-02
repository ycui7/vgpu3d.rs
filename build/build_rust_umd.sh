#!/bin/bash
# Build vgpu_d3d11.dll from the Rust UMD crate linked with the Triton C DDI
# objects (the C backend / C objects stay untouched).
set -eu
R=${R:-/workspace/driver}; M=${VGPU_TRITON_SRC:-$R/upstream/triton/mesa}; N=$M/src/virtio/neptune
O=$R/out/umd3d-rust-build; P=$R/out/umd3d-rust; C=$R/out/rust-umd-c
T=x86_64-w64-mingw32; DLL=vgpu_d3d11; DX=dxvk
mkdir -p "$O" "$P" "$C"
CC=$T-gcc-posix
CFLAGS="-O2 -g -std=gnu11 -DWIN32_LEAN_AND_MEAN -DCOBJMACROS -DVGPU_DXVK_INPROC -DD3D11_IA_VERTEX_INPUT_STRUCTURE_ELEMENTS_COMPONENTS=32 -D__WINE_D3D10EFFECT_H -I$R/build/mingw-compat -I$R/out/umd3d-build -I$R/out/winddk -include vgpu_mingw_ddk.h -include stddef.h -I$N/triton -I$N -I$M/src -I$M/include -I$M/src/util -I$M/src/virtio -Wno-unused-function"

# Triton DDI C objects (unchanged, external tree).
for f in tritonDDI tritonResource tritonView tritonState tritonShader tritonDxbc tritonQuery \
         tritonDxgi tritonPresent tritonKm tritonHostCaps \
         tritonDDI12 tritonResource12 tritonDescriptor12 tritonList12 tritonPipeline12 tritonPresent12 tritonQueue12 \
         tritonDxil; do
  extra=""
  case $f in
    tritonDDI) extra="-DOpenAdapter10_2=vgpu_c_OpenAdapter10_2" ;;
    tritonDDI12) extra="-DOpenAdapter12=vgpu_c_OpenAdapter12" ;;
  esac
  $CC $CFLAGS $extra -c -o $C/$f.o $N/triton/$f.c
done
if [ ! -f "$R/out/umd3d-build/extra_guids.o" ]; then
  mkdir -p "$R/out/umd3d-build"
  $CC -O2 -c -o "$R/out/umd3d-build/extra_guids.o" "$R/build/extra_guids.c"
fi
cp "$R/out/umd3d-build/extra_guids.o" "$C/"

# Legacy C backend retired (phase 4): vgpu_triton_backend.c is no longer
# compiled; the Rust crate provides its symbols (including DllMain and the
# shared-texture format tables). vgpu_d3d12_backend.c still holds the D3D12
# blt-present glue (vgpuBlt12*); its npt_* stubs are Rust.
if [ -z "${VGPU_RUST_UMD_ONLY:-}" ] && [ -f $R/src/umd3d/vgpu_d3d12_backend.c ]; then
  rm -f $C/vgpu_triton_backend.o
  $CC $CFLAGS -DVGPU_RUST_SIMD -DVGPU_RUST_DX12 -c -o $C/vgpu_d3d12_backend.o $R/src/umd3d/vgpu_d3d12_backend.c
fi

[ -d "$R/rust/vendor" ] || tar xzf "$R/rust/vendor.tar.gz" -C "$R/rust"
cd "$R/rust"
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$R/out/rust-target}
export CARGO_NET_OFFLINE=true
VGPU_C_OBJ_DIR=$C cargo build --release --offline --target x86_64-pc-windows-gnu -p vgpu3d-umd "$@"
$T-strip -o "$P/$DLL.dll" "$CARGO_TARGET_DIR/x86_64-pc-windows-gnu/release/$DLL.dll"
cp "$R/out/$DX/${DX}_d3d11.dll" "$R/out/$DX/${DX}_dxgi.dll" "$P/"
ls -la "$P"
$T-objdump -p "$P/$DLL.dll" | sed -n '/Export/,/^$/p' | head -30
