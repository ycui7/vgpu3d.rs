#!/bin/bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# End-to-end reproducible source build for vgpu3d.rs inside vgpu3d-builder-rust.
# Compiles viogpu3d.sys (KMD), Rust vgpu_d3d11.dll (UMD), WOW64 vgpu_d3d11_32.dll,
# P4 shared-WSI vulkan_virtio{,32}.dll (Mesa Venus), patched DXVK (64+32), and
# Rust vgpu_bench.exe + vgpu_tear_check.exe, then stages out/vgpu3d-rs-<ver>.zip.
set -euo pipefail

R="${R:-/workspace/driver}"
cd "$R"

CREATED_TOOLCHAIN_LINK=0
P4_TMP=""
cleanup() {
  if [ -n "$P4_TMP" ] && [ -d "$P4_TMP" ]; then
    rm -rf "$P4_TMP"
  fi
  if [ "$CREATED_TOOLCHAIN_LINK" = 1 ] && [ -L "$R/toolchain" ]; then
    rm -f "$R/toolchain"
  fi
}
trap cleanup EXIT

if [ ! -e "$R/toolchain" ]; then
  ln -s /opt/toolchain "$R/toolchain"
  CREATED_TOOLCHAIN_LINK=1
fi

mkdir -p "$R/upstream/triton" "$R/out"

# Exact pinned osy/virtio-win-mesa neptune commit matching patches/triton-mesa-vgpu-m1.patch
TRITON_MESA_COMMIT="${TRITON_MESA_COMMIT:-5f48a9ac8f5382e4064271fff68912ea724b27c6}"
DXVK_TAG="${DXVK_TAG:-v3.1.1}"

echo "=== [1/8] Fetch & verify pinned upstream source trees ==="
if [ ! -d "$R/upstream/triton/mesa/.git" ]; then
  git clone --depth 80 --branch neptune https://github.com/osy/virtio-win-mesa.git "$R/upstream/triton/mesa"
fi
git -C "$R/upstream/triton/mesa" checkout -q "$TRITON_MESA_COMMIT"

if [ ! -d "$R/upstream/dxvk/.git" ]; then
  git clone --depth 1 --branch "$DXVK_TAG" --recurse-submodules https://github.com/doitsujin/dxvk.git "$R/upstream/dxvk"
fi
DXVK_STAMP="$R/out/.vgpu-dxvk-ready"
DXVK_HASH="$(
  {
    printf '%s\n' "$DXVK_TAG"
    sha256sum "$R/patches/dxvk-vgpu.patch"
  } | sha256sum | awk '{print $1}'
)"
if [ ! -f "$DXVK_STAMP" ] || [ "$(cat "$DXVK_STAMP")" != "$DXVK_HASH" ]; then
  git -C "$R/upstream/dxvk" checkout -f "$DXVK_TAG"
  git -C "$R/upstream/dxvk" clean -fd
  (cd "$R/upstream/dxvk" && git apply -p1 "$R/patches/dxvk-vgpu.patch")
  printf '%s\n' "$DXVK_HASH" > "$DXVK_STAMP"
fi

# BASE_ZIP supplies prebuilt redistributables not built by build_all.sh
# (libgallium_wgl{,32}.dll, vkd3d{,32}_d3d12core.dll, clvk.dll, vgpusrv.exe,
# viogpuap.exe, and Inf2Cat.exe / catalog helpers).
BASE_ZIP="$R/out/base-vgpu3d-m1.zip"
BASE_ZIP_SHA256="8200029903be580294539906c5c99fe65001f026a0a848af02e04eaa9168277e"
if [ ! -f "$BASE_ZIP" ]; then
  curl -fsSL -o "$BASE_ZIP" \
    "https://github.com/fastchain/vgpu3d/releases/download/v1.0.26360.2142/vgpu3d-m1.zip"
fi
echo "${BASE_ZIP_SHA256}  ${BASE_ZIP}" | sha256sum -c -

echo "=== [2/8] Materialize patched P4 Triton/Mesa source tree ==="
P4_SRC="$R/out/triton-mesa-p4"
P4_STAMP="$R/out/.vgpu-p4-ready"
P4_HASH="$(
  {
    printf '%s\n' "$TRITON_MESA_COMMIT"
    sha256sum "$R/patches/triton-mesa-vgpu-m1.patch" "$R/patches/triton-mesa-vgpu-p4-wsi.patch"
  } | sha256sum | awk '{print $1}'
)"
if [ ! -d "$P4_SRC" ] || [ ! -f "$P4_STAMP" ] || [ "$(cat "$P4_STAMP")" != "$P4_HASH" ]; then
  rm -rf "$P4_SRC" "$P4_STAMP" "$R/out/triton-venus-p4-build" "$R/out/triton-venus32-p4-build"
  P4_TMP="$(mktemp -d "$R/out/.triton-mesa-p4.XXXXXX")"
  git -C "$R/upstream/triton/mesa" archive "$TRITON_MESA_COMMIT" | tar -x -C "$P4_TMP"
  (
    cd "$P4_TMP"
    git init -q
    git apply -p1 "$R/patches/triton-mesa-vgpu-m1.patch"
    git apply -p1 "$R/patches/triton-mesa-vgpu-p4-wsi.patch"
    rm -rf .git
  )
  mv "$P4_TMP" "$P4_SRC"
  P4_TMP=""
  printf '%s\n' "$P4_HASH" > "$P4_STAMP"
fi

echo "=== [3/8] Stage WDK/SDK DDI headers for MinGW (out/winddk) ==="
W="$R/out/winddk"
I="$R/toolchain/wdk/c/Include/10.0.26100.0"
S="$R/toolchain/sdk/c/Include/10.0.26100.0"
mkdir -p "$W"
for h in d3d10TokenizedProgramFormat.hpp d3d11TokenizedProgramFormat.hpp d3d12TokenizedProgramFormat.hpp \
         d3d10umddi.h d3d12umddi.h d3dkmddi.h d3dkmdt.h d3dumddi.h dxgiddi.h dxmini.h; do
  if [ ! -f "$W/$h" ]; then
    found="$(find "$I" "$S" -iname "$h" | head -n 1)"
    if [ -n "$found" ]; then
      cp "$found" "$W/$h"
    fi
  fi
done
for h in d3dkmthk.h d3dukmdt.h; do
  [ -f "$W/$h" ] || cp "$S/shared/$h" "$W/"
done
if [ ! -f "$W/vgpu_mingw_ddk.h" ]; then
  printf '/* vgpu: SAL annotations used by WDK DDI headers that MinGW lacks. */\n#pragma once\n#include <sal.h>\n#ifndef _Maybenull_\n#define _Maybenull_\n#endif\n' > "$W/vgpu_mingw_ddk.h"
fi

echo "=== [4/8] Build WDDM kernel driver viogpu3d.sys (release) ==="
bash "$R/build/build_kmd3d.sh" release "$R/src/kmd3d"

echo "=== [5/8] Build patched DXVK (64-bit + 32-bit) ==="
bash "$R/build/build_dxvk.sh" 64
bash "$R/build/build_dxvk.sh" 32

echo "=== [6/8] Build P4 shared-WSI Mesa Venus ICD (64-bit debugoptimized + 32-bit) ==="
for arch in 64 32; do
  if [ "$arch" = 64 ]; then
    B="$R/out/triton-venus-p4-build"; P="$R/out/triton-venus-p4"; XF="$R/build/mesa/mingw64.ini"; T=x86_64-w64-mingw32; DLL=vulkan_virtio
  else
    B="$R/out/triton-venus32-p4-build"; P="$R/out/triton-venus32-p4"; XF="$R/build/mesa/mingw32.ini"; T=i686-w64-mingw32; DLL=vulkan_virtio32
  fi
  CARGS="-I$W -include vgpu_mingw_ddk.h -D_assert=vgpu_mesa_assert -D_wassert=vgpu_mesa_wassert"
  if [ ! -f "$B/build.ninja" ]; then
    meson setup "$B" "$P4_SRC" --cross-file "$XF" --buildtype=debugoptimized \
      -Dvulkan-drivers=virtio -Dgallium-drivers= -Dplatforms=windows -Dllvm=disabled -Dopengl=false \
      -Dgles1=disabled -Dgles2=disabled -Degl=disabled -Dglx=disabled -Dzstd=disabled -Dbuild-tests=false \
      -Dvideo-codecs= -Dspirv-tools=disabled -Dexpat=disabled -Dshader-cache=disabled -Dvulkan-layers= \
      -Dtools= -Ddefault_library=static -Db_ndebug=false -Dc_link_args=-static -Dcpp_link_args=-static \
      "-Dc_args=$CARGS" "-Dcpp_args=-I$W"
  fi
  ninja -C "$B" src/virtio/vulkan/vulkan_virtio.dll
  mkdir -p "$P"
  $T-strip -o "$P/$DLL.dll" "$B/src/virtio/vulkan/vulkan_virtio.dll"
  cp "$B/src/virtio/vulkan/vulkan_virtio.dll" "$P/$DLL.debug.dll"
done

echo "=== [7/8] Build Rust 64-bit UMD + WOW64 32-bit UMD + Rust tools (incl. vramalloc) ==="
VGPU_TRITON_SRC="$P4_SRC" bash "$R/build/build_rust_umd.sh"

M="$P4_SRC"; N="$M/src/virtio/neptune"; O32="$R/out/umd3d32-build"; P32="$R/out/umd3d32"
mkdir -p "$O32" "$P32"
CC32=i686-w64-mingw32-gcc-posix
CFLAGS32="-O2 -g -std=gnu11 -DWIN32_LEAN_AND_MEAN -DCOBJMACROS -DVGPU_DXVK_INPROC -DD3D11_IA_VERTEX_INPUT_STRUCTURE_ELEMENTS_COMPONENTS=32 -D__WINE_D3D10EFFECT_H -I$R/build/mingw-compat -I$W -include vgpu_mingw_ddk.h -include stddef.h -I$N/triton -I$N -I$M/src -I$M/include -I$M/src/util -I$M/src/virtio -Wno-unused-function"
objs32=()
for f in tritonDDI tritonResource tritonView tritonState tritonShader tritonDxbc tritonQuery \
         tritonDxgi tritonPresent tritonKm tritonHostCaps \
         tritonDDI12 tritonResource12 tritonDescriptor12 tritonList12 tritonPipeline12 tritonPresent12 tritonQueue12 \
         tritonDxil; do
  $CC32 $CFLAGS32 -c -o "$O32/$f.o" "$N/triton/$f.c"
  objs32+=("$O32/$f.o")
done
for f in vgpu_triton_backend vgpu_d3d12_backend; do
  $CC32 $CFLAGS32 -c -o "$O32/$f.o" "$R/src/umd3d/$f.c"
  objs32+=("$O32/$f.o")
done
$CC32 -O2 -c -o "$O32/extra_guids.o" "$R/build/extra_guids.c"
objs32+=("$O32/extra_guids.o")
printf 'LIBRARY vgpu_d3d11_32.dll\nEXPORTS\n    OpenAdapter10_2=OpenAdapter10_2@4\n    OpenAdapter12=OpenAdapter12@4\n' > "$O32/vgpu_d3d11_32.def"
$CC32 -shared -o "$O32/vgpu_d3d11_32.dll" "${objs32[@]}" "$O32/vgpu_d3d11_32.def" -Wl,--allow-multiple-definition -static -ldxguid -luuid -lgdi32 -luser32 -lole32 -ladvapi32
i686-w64-mingw32-strip -o "$P32/vgpu_d3d11_32.dll" "$O32/vgpu_d3d11_32.dll"

bash "$R/build/build_rust_tools.sh"

echo "=== [8/8] Stage complete source-built package zip ==="
STAGE="$R/out/package-vgpu3d-rs"
PKG="$STAGE/vgpu3d"
rm -rf "$STAGE"
mkdir -p "$STAGE"
(cd "$STAGE" && unzip -q "$BASE_ZIP")

cp "$R/out/kmd3d/viogpu3d.sys" "$R/out/kmd3d/viogpu3d.pdb" "$PKG/"
cp "$R/out/triton-venus-p4/vulkan_virtio.dll" "$PKG/"
cp "$R/out/triton-venus32-p4/vulkan_virtio32.dll" "$PKG/"
cp "$R/out/umd3d-rust/vgpu_d3d11.dll" "$PKG/"
cp "$R/out/umd3d32/vgpu_d3d11_32.dll" "$PKG/"
cp "$R/out/dxvk/dxvk_d3d11.dll" "$R/out/dxvk/dxvk_dxgi.dll" "$PKG/"
cp "$R/out/dxvk32/dxvk32_d3d11.dll" "$R/out/dxvk32/dxvk32_dxgi.dll" "$PKG/"
cp "$R/src/kmd3d-inf/vgpu3d.inf" "$R/src/kmd3d-inf/virtio_icd.json" "$R/src/kmd3d-inf/virtio_icd32.json" "$PKG/"

VER_TAIL=$(( $(date -u +%s) % 86400 / 2 ))
DRV_VER="1.0.$(date -u +%y%j).${VER_TAIL}"
INF_DATE="$(python3 -I -c "from datetime import datetime, timezone, timedelta; print((datetime.now(timezone.utc) - timedelta(days=1)).strftime('%m/%d/%Y'))")"
sed -i "s#^DriverVer=.*#DriverVer=${INF_DATE},${DRV_VER}#" "$PKG/vgpu3d.inf"
sed -i 's/^\(HKR,"Parameters","DebugLevel",%REG_DWORD%,\)4/\12/' "$PKG/vgpu3d.inf"

mkdir -p "$PKG/tools"
x86_64-w64-mingw32-strip -o "$PKG/tools/vgpu_bench.exe" "$R/out/bench_rust/vgpu_bench.exe"
x86_64-w64-mingw32-strip -o "$PKG/tools/vgpu_tear_check.exe" "$R/out/bench_rust/vgpu_tear_check.exe"
x86_64-w64-mingw32-strip -o "$PKG/tools/vramalloc.exe" "$R/out/rust-tools/vramalloc.exe"
cp "$R/tools/windows/install.ps1" "$R/tools/windows/uninstall3d.ps1" "$PKG/"
sed -i "s/'vgpu.sys'/'viogpu3d.sys'/; s/'vgpu.inf'/'vgpu3d.inf'/; s/'vgpu.cat'/'vgpu3d.cat'/" "$PKG/install.ps1"

OUT_ZIP="$R/out/vgpu3d-rs-${DRV_VER}.zip"
rm -f "$OUT_ZIP" "$R/out/vgpu3d-rs-latest.zip"
(
  cd "$STAGE"
  python3 -I -c "
import zipfile, os
with zipfile.ZipFile('$OUT_ZIP', 'w', zipfile.ZIP_DEFLATED) as z:
    for d, _, fs in os.walk('vgpu3d'):
        for f in sorted(fs):
            z.write(os.path.join(d, f))
"
)
ln -sf "$(basename "$OUT_ZIP")" "$R/out/vgpu3d-rs-latest.zip"
ls -lh "$OUT_ZIP"
sha256sum "$OUT_ZIP"
