#!/bin/bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
set -eu
T=/opt/toolchain
V=10.0.26100.0
exec clang-19 --driver-mode=cl /nologo --target=x86_64-pc-windows-msvc \
  -Xclang -ivfsoverlay -Xclang "$T/vfs_headers.yaml" \
  -fms-extensions -fms-compatibility \
  /D_WIN32_WINNT=0x0A00 /DNTDDI_VERSION=0x0A00000C /DWINVER=0x0A00 \
  -Wno-ignored-attributes -Wno-pragma-pack -Wno-unknown-pragmas \
  -Wno-microsoft-anon-tag -Wno-nonportable-include-path \
  -Wno-invalid-token-paste -Wno-c++11-narrowing \
  -Wno-unused-value -Wno-switch -Wno-microsoft-enum-value \
  -Wno-deprecated-declarations -Wno-missing-field-initializers \
  -Wno-incompatible-function-pointer-types -Wno-writable-strings \
  -imsvc "$T/wdk/c/Include/$V/km/crt" \
  -imsvc "$T/wdk/c/Include/$V/km" \
  -imsvc "$T/wdk/c/Include/$V/shared" \
  -imsvc "$T/sdk/c/Include/$V/shared" \
  -imsvc "$T/sdk/c/Include/$V/um" \
  -imsvc "$T/sdk/c/Include/$V/ucrt" \
  "$@"
