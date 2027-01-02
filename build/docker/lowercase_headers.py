#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
"""Generate a case-insensitive Clang VFS overlay for WDK/SDK headers + lowercase .lib symlinks."""
import json
import os
from pathlib import Path


def build_dir_node(path: Path, *, is_root: bool = False) -> dict:
    contents = []
    for entry in sorted(path.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_dir():
            contents.append(build_dir_node(entry, is_root=False))
        elif entry.is_file():
            contents.append(
                {
                    "name": entry.name,
                    "type": "file",
                    "external-contents": str(entry),
                }
            )
    return {
        "name": str(path) if is_root else path.name,
        "type": "directory",
        "contents": contents,
    }


roots = []
for inc_root in ("/opt/toolchain/wdk/c/Include", "/opt/toolchain/sdk/c/Include"):
    p = Path(inc_root)
    if p.is_dir():
        roots.append(build_dir_node(p, is_root=True))

vfs = {
    "version": 0,
    "case-sensitive": False,
    "roots": roots,
}
Path("/opt/toolchain/vfs_headers.yaml").write_text(json.dumps(vfs, indent=1), encoding="utf-8")

for lib_root in ("/opt/toolchain/wdk/c/Lib", "/opt/toolchain/sdk/c/Lib"):
    if not os.path.isdir(lib_root):
        continue
    for dp, _dns, fns in os.walk(lib_root):
        for name in fns:
            low = name.lower()
            if low != name:
                dst = os.path.join(dp, low)
                if not os.path.exists(dst):
                    os.symlink(name, dst)
