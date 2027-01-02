//! Raw Win32 / COM FFI helpers for the UMD backend.
//!
//! Safe-ish wrappers over the handful of Win32 APIs and COM vtables the
//! backend uses, plus constants/HRESULT helpers shared by all modules.
//! All `unsafe` in this module is confined to the FFI declarations and the
//! thin call helpers; every caller documents its pointer invariants.

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]

use core::ffi::{c_char, c_int, c_void, CStr};
use core::fmt::{self, Arguments, Write};
use core::sync::atomic::{AtomicPtr, Ordering};
use std::sync::OnceLock;

pub type BOOL = i32;
pub type BOOLEAN = u8;
pub type BYTE = u8;
pub type CHAR = c_char;
pub type DWORD = u32;
pub type FLOAT = f32;
pub type HANDLE = *mut c_void;
pub type HMODULE = *mut c_void;
pub type HRESULT = i32;
pub type LSTATUS = i32;
pub type LONG = i32;
pub type LONGLONG = i64;
pub type NTSTATUS = i32;
pub type UINT = u32;
pub type ULONG = u32;
pub type ULONG_PTR = usize;
pub type USHORT = u16;
pub type WCHAR = u16;
pub type SIZE_T = usize;

pub const S_OK: HRESULT = 0;
pub const S_FALSE: HRESULT = 1;
pub const E_NOTIMPL: HRESULT = 0x8000_4001u32 as i32;
pub const E_NOINTERFACE: HRESULT = 0x8000_4002u32 as i32;
pub const E_POINTER: HRESULT = 0x8000_4003u32 as i32;
pub const E_FAIL: HRESULT = 0x8000_4005u32 as i32;
pub const E_UNEXPECTED: HRESULT = 0x8000_FFFFu32 as i32;
pub const E_OUTOFMEMORY: HRESULT = 0x8007_000Eu32 as i32;
pub const E_INVALIDARG: HRESULT = 0x8007_0057u32 as i32;

pub const fn succeeded(hr: HRESULT) -> bool {
    hr >= 0
}
pub const fn failed(hr: HRESULT) -> bool {
    hr < 0
}
pub const fn nt_success(st: NTSTATUS) -> bool {
    st >= 0
}
/// `HRESULT_FROM_WIN32(x)` from winerror.h.
pub const fn hresult_from_win32(x: u32) -> HRESULT {
    ((x & 0xFFFF) | 0x8007_0000u32) as i32
}

pub const ERROR_SUCCESS: LSTATUS = 0;
pub const RRF_RT_REG_SZ: u32 = 0x0000_0002;
pub const RRF_RT_REG_DWORD: u32 = 0x0000_0010;
pub const RRF_SUBKEY_WOW6464KEY: u32 = 0x0001_0000;

pub const MAX_PATH: usize = 260;
pub const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;
pub const INVALID_HANDLE_VALUE: HANDLE = usize::MAX as HANDLE;
pub const DLL_PROCESS_ATTACH: u32 = 1;
pub const DLL_PROCESS_DETACH: u32 = 0;
pub const SM_REMOTESESSION: c_int = 0x1000;

pub const WAIT_OBJECT_0: u32 = 0;
pub const WAIT_TIMEOUT: u32 = 258;
pub const WAIT_FAILED: u32 = 0xFFFF_FFFF;
pub const INFINITE: u32 = 0xFFFF_FFFF;
pub const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: u32 = 0x0000_0002;
pub const TIMER_ALL_ACCESS: u32 = 0x001F_0003;
pub const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;

pub const GENERIC_WRITE: u32 = 0x4000_0000;
pub const CREATE_ALWAYS: u32 = 2;
pub const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;

pub const D3D_DRIVER_TYPE_HARDWARE: u32 = 1;
pub const D3D11_CREATE_DEVICE_DEBUG: u32 = 0x2;
pub const D3D11_USAGE_DEFAULT: u32 = 0;
pub const D3D11_USAGE_STAGING: u32 = 3;
pub const D3D11_CPU_ACCESS_READ: u32 = 0x0002_0000;
pub const D3D11_MAP_READ: u32 = 1;
pub const D3D11_RESOURCE_MISC_SHARED: u32 = 0x2;
pub const D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX: u32 = 0x100;
pub const D3D11_RESOURCE_MISC_SHARED_NTHANDLE: u32 = 0x800;
pub const D3D11_FENCE_FLAG_NONE: u32 = 0;
pub const D3D11_TEXTURE_LAYOUT_UNDEFINED: u32 = 0;

pub const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
pub const DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: u32 = 29;
pub const DXGI_FORMAT_R8G8B8A8_TYPELESS: u32 = 27;
pub const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
pub const DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: u32 = 91;
pub const DXGI_FORMAT_B8G8R8A8_TYPELESS: u32 = 90;
pub const DXGI_FORMAT_B8G8R8X8_UNORM: u32 = 88;
pub const DXGI_FORMAT_B8G8R8X8_UNORM_SRGB: u32 = 93;
pub const DXGI_FORMAT_B8G8R8X8_TYPELESS: u32 = 92;
pub const DXGI_FORMAT_A8_UNORM: u32 = 65;
pub const DXGI_FORMAT_R8_UNORM: u32 = 61;
pub const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
pub const DXGI_FORMAT_R16G16B16A16_TYPELESS: u32 = 9;
pub const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
pub const DXGI_FORMAT_R10G10B10A2_TYPELESS: u32 = 23;
pub const DXGI_FORMAT_B5G6R5_UNORM: u32 = 85;
pub const DXGI_FORMAT_B5G5R5A1_UNORM: u32 = 86;
pub const DXGI_FORMAT_B4G4R4A4_UNORM: u32 = 115;

/// GUID with the same layout as `windows.h`'s `GUID` / bindgen's `GUID`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

pub const fn guid(d1: u32, d2: u16, d3: u16, d4: [u8; 8]) -> Guid {
    Guid { data1: d1, data2: d2, data3: d3, data4: d4 }
}

/// Process-global module handle, set by `DllMain`.
static SELF_MODULE: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());

pub fn set_self_module(h: HMODULE) {
    SELF_MODULE.store(h, Ordering::Release);
}

pub fn self_module() -> HMODULE {
    SELF_MODULE.load(Ordering::Acquire)
}

extern "system" {
    pub fn GetModuleHandleA(name: *const c_char) -> HMODULE;
    pub fn GetModuleHandleW(name: *const u16) -> HMODULE;
    pub fn LoadLibraryA(name: *const c_char) -> HMODULE;
    pub fn LoadLibraryW(name: *const u16) -> HMODULE;
    pub fn LoadLibraryExW(name: *const u16, file: HANDLE, flags: u32) -> HMODULE;
    pub fn GetProcAddress(module: HMODULE, name: *const c_char) -> *mut c_void;
    pub fn GetModuleFileNameA(module: HMODULE, buf: *mut c_char, size: u32) -> u32;
    pub fn GetModuleFileNameW(module: HMODULE, buf: *mut u16, size: u32) -> u32;
    pub fn GetLastError() -> u32;
    #[cfg(target_os = "windows")]
    pub fn OutputDebugStringA(line: *const c_char);
    pub fn RegGetValueA(
        hkey: HANDLE,
        subkey: *const c_char,
        value: *const c_char,
        flags: u32,
        type_: *mut u32,
        data: *mut c_void,
        size: *mut u32,
    ) -> LSTATUS;
    pub fn QueryPerformanceCounter(out: *mut i64) -> BOOL;
    pub fn QueryPerformanceFrequency(out: *mut i64) -> BOOL;
    #[cfg(target_os = "windows")]
    pub fn Sleep(ms: u32);
    pub fn SwitchToThread() -> BOOL;
    pub fn GetTickCount64() -> u64;
    pub fn GetEnvironmentVariableA(name: *const c_char, buf: *mut c_char, size: u32) -> u32;
    pub fn GetSystemMetrics(index: c_int) -> c_int;
    pub fn GetCurrentProcessId() -> u32;
    pub fn CreateDirectoryA(path: *const c_char, attrs: *mut c_void) -> BOOL;
    pub fn CreateFileA(
        name: *const c_char,
        access: u32,
        share: u32,
        security: *mut c_void,
        disposition: u32,
        flags: u32,
        template: HANDLE,
    ) -> HANDLE;
    pub fn WriteFile(file: HANDLE, buf: *const c_void, len: u32, written: *mut u32, overlapped: *mut c_void) -> BOOL;
    pub fn CloseHandle(h: HANDLE) -> BOOL;
    pub fn CreateEventW(
        attrs: *mut c_void,
        manual_reset: BOOL,
        initial_state: BOOL,
        name: *const u16,
    ) -> HANDLE;
    pub fn WaitForSingleObject(h: HANDLE, ms: u32) -> u32;
    pub fn CreateWaitableTimerExW(
        attrs: *mut c_void,
        name: *const u16,
        flags: u32,
        access: u32,
    ) -> HANDLE;
    pub fn SetWaitableTimer(
        timer: HANDLE,
        due: *const i64,
        period: i32,
        completion: *mut c_void,
        arg: *mut c_void,
        resume: BOOL,
    ) -> BOOL;
    pub fn CreateThread(
        attrs: *mut c_void,
        stack: usize,
        start: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
        arg: *mut c_void,
        flags: u32,
        tid: *mut u32,
    ) -> HANDLE;
    pub fn SetThreadPriority(thread: HANDLE, priority: i32) -> BOOL;
    pub fn DisableThreadLibraryCalls(module: HMODULE) -> BOOL;
}

// Host-test stubs for the two Win32 calls reachable from the pure-logic unit
// tests (the UMD itself is only built for the Windows target).
#[cfg(not(target_os = "windows"))]
pub fn OutputDebugStringA(_line: *const c_char) {}
#[cfg(not(target_os = "windows"))]
pub fn Sleep(_ms: u32) {}

/// `HKEY_LOCAL_MACHINE` (0x80000002).
pub const HKEY_LOCAL_MACHINE: HANDLE = 0x8000_0002usize as HANDLE;

/// Builds a UTF-16 array from an ASCII byte literal at compile time. Include
/// the trailing NUL in the literal for APIs that expect a wide C string.
/// `const fn`, so range-proven indexing stays (`slice::get` is not const-stable;
/// the loop bound guarantees `i < N`).
#[allow(clippy::indexing_slicing)]
pub const fn wide<const N: usize>(s: &[u8; N]) -> [u16; N] {
    let mut out = [0u16; N];
    let mut i = 0;
    while i < N {
        out[i] = s[i] as u16;
        i += 1;
    }
    out
}

/// Reinterprets a raw function address as a typed entry point; `None` for NULL.
///
/// # Safety
/// `addr` must be NULL or the address of a function whose signature matches
/// `Pfn`.
pub unsafe fn pfn_from_addr<Pfn: Copy>(addr: *mut c_void) -> Option<Pfn> {
    if addr.is_null() {
        None
    } else {
        // SAFETY: caller guarantees addr points to a function with signature Pfn.
        Some(unsafe { core::mem::transmute_copy::<*mut c_void, Pfn>(&addr) })
    }
}

/// Resolves an export of `module` as a typed function pointer. Returns `None`
/// when the module handle is null or the symbol is missing.
///
/// # Safety
/// `name` must be a NUL-terminated C string naming an export whose signature
/// matches `Pfn`.
pub unsafe fn get_proc_typed<Pfn: Copy>(module: HMODULE, name: &CStr) -> Option<Pfn> {
    if module.is_null() {
        return None;
    }
    // SAFETY: module is a loaded module handle (null checked above) and name
    // is a NUL-terminated C string.
    let addr = unsafe { GetProcAddress(module, name.as_ptr()) };
    // SAFETY: addr is either NULL or the address of `name`, whose signature the
    // caller guarantees matches Pfn.
    unsafe { pfn_from_addr::<Pfn>(addr) }
}

/// Returns the cached value in `slot`, or calls `probe` and latches its
/// result only when it succeeds. For `GetModuleHandle*`-based export probes,
/// an early miss (the module is not loaded yet) must stay uncached so a later
/// call can re-probe instead of permanently latching `None`.
pub(crate) fn latch_probe<T: Copy>(
    slot: &OnceLock<T>,
    probe: impl FnOnce() -> Option<T>,
) -> Option<T> {
    if let Some(&value) = slot.get() {
        return Some(value);
    }
    let value = probe()?;
    let _ = slot.set(value);
    Some(value)
}

/// Size of the stack buffer `tr_log` formats into (including `\n` and NUL).
const TR_LOG_BUF_LEN: usize = 512;
/// Max text bytes before the trailing `\n`; leaves 510 for the line.
const TR_LOG_TEXT_MAX: usize = TR_LOG_BUF_LEN - 2;

/// Minimal `core::fmt::Write` sink over a borrowed stack slice. Writes past
/// the end are dropped, mirroring `_snprintf_s(buf, n, _TRUNCATE, ...)`.
struct StackBuf<'a> {
    buf: &'a mut [u8],
    len: usize,
}

impl Write for StackBuf<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        let space = self.buf.len().saturating_sub(self.len);
        let take = bytes.len().min(space);
        if let (Some(dst), Some(src)) = (
            self.buf.get_mut(self.len..self.len + take),
            bytes.get(..take),
        ) {
            dst.copy_from_slice(src);
        }
        self.len += take;
        Ok(())
    }
}

/// Formats `"Triton: " + args + "\n"` into `buf`, truncating the text at
/// `TR_LOG_TEXT_MAX` bytes and NUL-terminating. Returns the byte count
/// including the NUL.
fn format_tr_log(args: Arguments, buf: &mut [u8; TR_LOG_BUF_LEN]) -> usize {
    let len = {
        let mut sb = StackBuf { buf: &mut buf[..], len: 0 };
        let _ = sb.write_str("Triton: ");
        let _ = sb.write_fmt(args);
        sb.len.min(TR_LOG_TEXT_MAX)
    };
    if let Some(b) = buf.get_mut(len) {
        *b = b'\n';
    }
    if let Some(b) = buf.get_mut(len + 1) {
        *b = 0;
    }
    len + 2
}

/// `TR_LOG` equivalent: `"Triton: " + msg + "\n"`, truncated to 511 bytes
/// like `_snprintf_s(buf, 512, _TRUNCATE, ...)`, sent via OutputDebugStringA.
/// Zero heap allocation, so it is safe from `DllMain` under the loader lock.
pub fn tr_log(args: Arguments) {
    let mut buf = [0u8; TR_LOG_BUF_LEN];
    format_tr_log(args, &mut buf);
    // SAFETY: buf is NUL-terminated and valid for the OutputDebugStringA call.
    unsafe { OutputDebugStringA(buf.as_ptr() as *const c_char) };
}

#[macro_export]
macro_rules! tr_log {
    ($($arg:tt)*) => { $crate::winapi::tr_log(format_args!($($arg)*)) };
}

/// Copies `name` into a NUL-terminated stack buffer. Returns `None` when the
/// name does not fit or contains an interior NUL.
fn fill_cstr<'a>(name: &str, buf: &'a mut [u8]) -> Option<&'a core::ffi::CStr> {
    let bytes = name.as_bytes();
    if bytes.len() >= buf.len() || bytes.contains(&0) {
        return None;
    }
    if let Some(dst) = buf.get_mut(..bytes.len()) {
        dst.copy_from_slice(bytes);
    }
    if let Some(b) = buf.get_mut(bytes.len()) {
        *b = 0;
    }
    core::ffi::CStr::from_bytes_with_nul(buf.get(..bytes.len() + 1)?).ok()
}

/// Reads a `REG_DWORD` under `HKLM\SOFTWARE\vgpu\<name>`, returning `def` if
/// missing (mirrors `vgpu_reg_dword`). Zero heap allocation; delegates to
/// `crate::os::reg_dword` after copying the `&str` name to a stack C string.
pub fn reg_dword(name: &str, def: u32) -> u32 {
    const NAME_MAX: usize = 128;
    let mut name_buf = [0u8; NAME_MAX];
    let Some(name_c) = fill_cstr(name, &mut name_buf) else {
        return def;
    };
    crate::os::reg_dword(name_c, def)
}

/// Wide path of `self_module` with `name` appended, mirroring
/// `GetModuleFileNameW` + strip to last `\` + `wcscat` + MAX_PATH check.
/// Returns `None` when the path does not fit.
pub fn sibling_wide_path(name: &[u16]) -> Option<Vec<u16>> {
    let mut path = [0u16; MAX_PATH];
    // SAFETY: path is MAX_PATH wchars; GetModuleFileNameW writes at most size.
    let n = unsafe { GetModuleFileNameW(self_module(), path.as_mut_ptr(), MAX_PATH as u32) } as usize;
    let mut n = n;
    while n > 0 && path.get(n - 1).copied() != Some(b'\\' as u16) {
        n -= 1;
    }
    if n >= MAX_PATH || n + name.len() + 1 >= MAX_PATH {
        return None;
    }
    if let Some(slot) = path.get_mut(n) {
        *slot = 0;
    }
    let mut out: Vec<u16> = path.get(..n).unwrap_or(&[]).to_vec();
    out.extend_from_slice(name);
    out.push(0);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tr_log_formats_with_prefix_newline_nul() {
        let mut buf = [0u8; TR_LOG_BUF_LEN];
        let n = format_tr_log(format_args!("hello {}x{}", 4, 5), &mut buf);
        assert_eq!(n, 19);
        assert_eq!(&buf[..8], b"Triton: ");
        assert_eq!(&buf[8..17], b"hello 4x5");
        assert_eq!(buf[17], b'\n');
        assert_eq!(buf[18], 0);
        assert!(buf[n..].iter().all(|&b| b == 0));
    }

    #[test]
    fn tr_log_truncates_long_messages_at_510_plus_newline_nul() {
        let mut buf = [0u8; TR_LOG_BUF_LEN];
        let msg = "x".repeat(1000);
        let n = format_tr_log(format_args!("{}", msg), &mut buf);
        assert_eq!(n, TR_LOG_BUF_LEN);
        assert_eq!(TR_LOG_BUF_LEN, 512);
        assert_eq!(buf[TR_LOG_TEXT_MAX], b'\n');
        assert_eq!(buf[511], 0);
        assert!(buf[..TR_LOG_TEXT_MAX].iter().all(|&b| b != 0));
        assert_eq!(&buf[..8], b"Triton: ");
        assert_eq!(buf[8], b'x');
    }

    #[test]
    fn stack_buf_write_truncates_without_panic() {
        let mut raw = [0u8; 4];
        let mut sb = StackBuf { buf: &mut raw[..], len: 0 };
        assert!(sb.write_str("abcdef").is_ok());
        assert_eq!(sb.len, 4);
        assert!(sb.write_str("z").is_ok());
        assert_eq!(sb.len, 4);
        assert_eq!(&sb.buf[..], &b"abcd"[..]);
    }

    #[test]
    fn fill_cstr_rejects_long_and_interior_nul() {
        let mut buf = [0u8; 4];
        let ok = fill_cstr("abc", &mut buf).unwrap();
        assert_eq!(ok.to_bytes(), b"abc");
        assert_eq!(buf[3], 0);
        assert!(fill_cstr("abcd", &mut buf).is_none());
        assert!(fill_cstr("a\0b", &mut buf).is_none());
        assert!(fill_cstr("", &mut buf).is_some());
    }

    #[test]
    fn latch_probe_never_latches_a_miss_and_stops_after_hit() {
        let slot: OnceLock<u32> = OnceLock::new();
        let mut calls = 0u32;
        let mut probe = || {
            calls += 1;
            if calls < 2 {
                None
            } else {
                Some(0x1234)
            }
        };
        assert_eq!(latch_probe(&slot, &mut probe), None);
        assert!(slot.get().is_none());
        assert_eq!(latch_probe(&slot, &mut probe), Some(0x1234));
        assert_eq!(slot.get(), Some(&0x1234));
        assert_eq!(latch_probe(&slot, &mut probe), Some(0x1234));
        assert_eq!(calls, 2);
    }
}
