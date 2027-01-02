//! Unified COM vtables, interface markers and RAII `ComPtr<T>`.
//!
//! Every custom COM vtable the UMD touches is defined once here:
//! `UnknownVtbl` / `ComVtbl` (IUnknown), `InteropDeviceVtbl` /
//! `InteropSurfaceVtbl` (DXVK's `IDXGIVkInterop*`), `DeviceFactoryVtbl`
//! (`ID3D12DeviceFactory`) and the DXGI/Bindgen-backed interface markers.
//!
//! `ComPtr<T>` owns one COM reference and releases it in `Drop`; the
//! `query_interface` helpers return `Result<ComPtr<T>, Hr>` so early returns
//! can never leak the returned interface.

use core::ffi::c_void;
use core::marker::PhantomData;
use core::ptr::NonNull;

use vgpu3d_abi::triton as tr;

use crate::error::Hr;
use crate::winapi::{self, Guid, HRESULT};

pub const IID_IUNKNOWN: Guid =
    winapi::guid(0x0000_0000, 0x0000, 0x0000, [0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46]);
pub const IID_IDXGI_RESOURCE: Guid = winapi::guid(
    0x035f_3ab4,
    0x482e,
    0x4e50,
    [0xb4, 0x1f, 0x8a, 0x7f, 0x8b, 0xd8, 0x96, 0x0b],
);
pub const IID_IDXGI_VK_INTEROP_DEVICE1: Guid = winapi::guid(
    0xe2ef_5fa5,
    0xdc21,
    0x4af7,
    [0x90, 0xc4, 0xf6, 0x7e, 0xf6, 0xa0, 0x93, 0x24],
);
pub const IID_IDXGI_VK_INTEROP_SURFACE: Guid = winapi::guid(
    0x5546_cf8c,
    0x77e7,
    0x4341,
    [0xb0, 0x5d, 0x8d, 0x4d, 0x50, 0x00, 0xe7, 0x7d],
);
pub const IID_ID3D12_RESOURCE: Guid = winapi::guid(
    0x6964_42be,
    0xa72e,
    0x4059,
    [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
);

/// Minimal IUnknown vtable for QueryInterface/AddRef/Release on foreign COM
/// objects. Every COM vtable starts with these three slots in this order.
#[repr(C)]
pub struct UnknownVtbl {
    pub query_interface:
        Option<unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT>,
    pub add_ref: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    pub release: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
}

/// Alias for the minimal IUnknown vtable (`kmt` used the `ComVtbl` name).
pub type ComVtbl = UnknownVtbl;

/// `IDXGIVkInteropDevice1` (DXVK `dxgi_interfaces.h` + vgpu patch) vtable.
#[repr(C)]
pub struct InteropDeviceVtbl {
    pub query_interface:
        Option<unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT>,
    pub add_ref: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    pub release: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    pub get_vulkan_handles: Option<
        unsafe extern "system" fn(
            *mut c_void,
            *mut *mut c_void,
            *mut *mut c_void,
            *mut *mut c_void,
        ),
    >,
    pub get_submission_queue: *const c_void,
    pub transition_surface_layout: *const c_void,
    pub flush_rendering_commands: *const c_void,
    pub lock_submission_queue: *const c_void,
    pub release_submission_queue: *const c_void,
    pub get_submission_queue1: *const c_void,
    pub create_texture2d_from_vk_image: *const c_void,
    pub create_texture2d_from_shared_handle: Option<
        unsafe extern "system" fn(
            *mut c_void,
            *const tr::D3D11_TEXTURE2D_DESC1,
            *mut c_void,
            *mut *mut c_void,
        ) -> HRESULT,
    >,
}

/// `IDXGIVkInteropSurface` (DXVK `dxgi_interfaces.h`) vtable.
#[repr(C)]
pub struct InteropSurfaceVtbl {
    pub query_interface:
        Option<unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT>,
    pub add_ref: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    pub release: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    pub get_device: Option<unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT>,
    pub get_vulkan_image_info: Option<
        unsafe extern "system" fn(
            *mut c_void,
            *mut *mut c_void,
            *mut c_void,
            *mut c_void,
        ) -> HRESULT,
    >,
}

/// `ID3D12DeviceFactory` (Agility SDK; not in the MinGW headers).
#[repr(C)]
pub struct DeviceFactoryVtbl {
    pub query_interface:
        Option<unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT>,
    pub add_ref: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    pub release: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    pub initialize_from_global_state: Option<unsafe extern "system" fn(*mut c_void) -> HRESULT>,
    pub apply_to_global_state: Option<unsafe extern "system" fn(*mut c_void) -> HRESULT>,
    pub set_flags: Option<unsafe extern "system" fn(*mut c_void, u32) -> HRESULT>,
    pub get_flags: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    pub get_configuration_interface: Option<
        unsafe extern "system" fn(
            *mut c_void,
            *const Guid,
            *const Guid,
            *mut *mut c_void,
        ) -> HRESULT,
    >,
    pub enable_experimental_features: Option<
        unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut c_void, *mut u32) -> HRESULT,
    >,
    pub create_device: Option<
        unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            tr::D3D_FEATURE_LEVEL,
            *const Guid,
            *mut *mut c_void,
        ) -> HRESULT,
    >,
}

/// Marker trait tying a COM interface pointer type to its IID and vtable.
pub trait ComInterface {
    const IID: Guid;
    type Vtbl;
}

/// Minimal IUnknown marker (for reference counting / QI round trips).
pub struct Unknown;

impl ComInterface for Unknown {
    const IID: Guid = IID_IUNKNOWN;
    type Vtbl = UnknownVtbl;
}

/// `IDXGIVkInteropDevice1`.
pub struct VkInteropDevice1;

impl ComInterface for VkInteropDevice1 {
    const IID: Guid = IID_IDXGI_VK_INTEROP_DEVICE1;
    type Vtbl = InteropDeviceVtbl;
}

/// `IDXGIVkInteropSurface`.
pub struct VkInteropSurface;

impl ComInterface for VkInteropSurface {
    const IID: Guid = IID_IDXGI_VK_INTEROP_SURFACE;
    type Vtbl = InteropSurfaceVtbl;
}

/// `IDXGIResource` (bindgen layout from `vgpu3d-abi::triton`).
pub struct DxgiResource;

impl ComInterface for DxgiResource {
    const IID: Guid = IID_IDXGI_RESOURCE;
    type Vtbl = tr::IDXGIResourceVtbl;
}

/// `IDXGIFactory1`.
pub struct DxgiFactory1;

impl ComInterface for DxgiFactory1 {
    const IID: Guid = winapi::guid(
        0x770a_ae78,
        0xf26f,
        0x4dba,
        [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    );
    type Vtbl = tr::IDXGIFactory1Vtbl;
}

/// `IDXGIAdapter`.
pub struct DxgiAdapter;

impl ComInterface for DxgiAdapter {
    const IID: Guid = winapi::guid(
        0x2411_e519,
        0x6df8,
        0x4757,
        [0xba, 0x51, 0x00, 0x82, 0x52, 0x49, 0xe0, 0x60],
    );
    type Vtbl = tr::IDXGIAdapterVtbl;
}

/// `ID3D12DeviceFactory`.
pub struct D3d12DeviceFactory;

impl ComInterface for D3d12DeviceFactory {
    const IID: Guid = winapi::guid(
        0x61f3_07d3,
        0xd34e,
        0x4e7c,
        [0x83, 0x74, 0x3b, 0xa4, 0xde, 0x23, 0xcc, 0xcb],
    );
    type Vtbl = DeviceFactoryVtbl;
}

/// `ID3D11Device5`.
pub struct D3d11Device5;

impl ComInterface for D3d11Device5 {
    const IID: Guid = winapi::guid(
        0x8ffd_e202,
        0xa0e7,
        0x45df,
        [0x9e, 0x01, 0xe8, 0x37, 0x80, 0x1b, 0x5e, 0xa0],
    );
    type Vtbl = tr::ID3D11Device5Vtbl;
}

/// `ID3D11Texture2D`.
pub struct D3d11Texture2D;

impl ComInterface for D3d11Texture2D {
    // IID_ID3D11Texture2D from d3d11.h: {6f15aaf2-d208-4e89-9ab4-489535d34f9c}
    const IID: Guid = winapi::guid(
        0x6f15_aaf2,
        0xd208,
        0x4e89,
        [0x9a, 0xb4, 0x48, 0x95, 0x35, 0xd3, 0x4f, 0x9c],
    );
    type Vtbl = tr::ID3D11Texture2DVtbl;
}

/// `ID3D11Fence`.
pub struct D3d11Fence;

impl ComInterface for D3d11Fence {
    const IID: Guid = winapi::guid(
        0xaffd_e9d1,
        0x1df7,
        0x4bb7,
        [0x8a, 0x34, 0x0f, 0x46, 0x25, 0x1d, 0xab, 0x80],
    );
    type Vtbl = tr::ID3D11FenceVtbl;
}

/// `ID3D12Resource` (only IUnknown slots are used; the interface is released
/// or handed to vkd3d's helper).
pub struct D3d12Resource;

impl ComInterface for D3d12Resource {
    const IID: Guid = IID_ID3D12_RESOURCE;
    type Vtbl = UnknownVtbl;
}

/// Owning COM interface pointer: releases its reference on `Drop`.
pub struct ComPtr<T: ComInterface> {
    ptr: NonNull<c_void>,
    _marker: PhantomData<fn() -> T>,
}

impl<T: ComInterface> ComPtr<T> {
    /// Wraps a raw interface pointer that the caller owns one reference to.
    /// Returns `None` for a `NULL` pointer.
    ///
    /// # Safety
    /// `ptr` must be `NULL` or a live COM interface pointer of type `T` with
    /// one reference owned by the caller.
    pub unsafe fn from_raw(ptr: *mut c_void) -> Option<Self> {
        NonNull::new(ptr).map(|ptr| Self {
            ptr,
            _marker: PhantomData,
        })
    }

    /// Borrows a live COM interface pointer by calling `IUnknown::AddRef`,
    /// returning an owning `ComPtr<T>` (or `None` if `ptr` is null or its
    /// `AddRef` slot is absent).
    ///
    /// # Safety
    /// `ptr` must be `NULL` or a live COM interface pointer of type `T`.
    pub unsafe fn add_ref_from_raw(ptr: *mut c_void) -> Option<Self> {
        let nn = NonNull::new(ptr)?;
        // SAFETY: every COM interface begins with an IUnknown vtable pointer.
        let vtbl = unsafe { *(nn.as_ptr() as *const *const UnknownVtbl) };
        if vtbl.is_null() {
            return None;
        }
        // SAFETY: `vtbl` is non-null and points to the live IUnknown vtable.
        let add_ref = unsafe { (*vtbl).add_ref }?;
        // SAFETY: calls `IUnknown::AddRef` on the live COM object.
        unsafe { add_ref(nn.as_ptr()) };
        Some(Self {
            ptr: nn,
            _marker: PhantomData,
        })
    }

    pub fn raw(&self) -> *mut c_void {
        self.ptr.as_ptr()
    }

    /// Borrows the object's vtable.
    ///
    /// # Safety
    /// `self` must hold a live COM object of type `T`.
    pub unsafe fn as_vtbl(&self) -> &T::Vtbl {
        // SAFETY: every COM object's first word is a pointer to its vtable.
        let vtbl = unsafe { *(self.ptr.as_ptr() as *const *const T::Vtbl) };
        // SAFETY: the vtable pointer belongs to the live object and is valid
        // for at least as long as the object reference in `self`.
        unsafe { &*vtbl }
    }

    /// Queries `U` on this object and owns the returned reference.
    ///
    /// # Safety
    /// `self` must hold a live COM object of type `T`.
    pub unsafe fn query_interface<U: ComInterface>(&self) -> Result<ComPtr<U>, Hr> {
        // SAFETY: self holds a live COM object; the first three slots of every
        // COM vtable are IUnknown. Reads QueryInterface, forwards the live
        // object, U's IID and a valid out-pointer, and takes ownership of the
        // returned reference on success.
        unsafe {
            let mut out: *mut c_void = core::ptr::null_mut();
            let vtbl = *(self.ptr.as_ptr() as *const *const UnknownVtbl);
            let qi = (*vtbl).query_interface.ok_or(Hr::E_NOINTERFACE)?;
            let hr = qi(self.ptr.as_ptr(), &U::IID, &mut out);
            Hr::check(hr)?;
            ComPtr::<U>::from_raw(out).ok_or(Hr::E_POINTER)
        }
    }

    /// Transfers ownership back to the caller without releasing.
    pub fn into_raw(self) -> *mut c_void {
        let ptr = self.ptr.as_ptr();
        core::mem::forget(self);
        ptr
    }
}

impl<T: ComInterface> Drop for ComPtr<T> {
    fn drop(&mut self) {
        // SAFETY: every COM object's first word is its IUnknown vtable.
        let vtbl = unsafe { *(self.ptr.as_ptr() as *const *const UnknownVtbl) };
        // SAFETY: reads the Release slot of the live object's vtable.
        let release = unsafe { (*vtbl).release };
        if let Some(release) = release {
            // SAFETY: `release` is the object's own Release and `self.ptr` is
            // the live reference we own.
            unsafe {
                release(self.ptr.as_ptr());
            }
        }
    }
}

/// Queries `T` on an arbitrary live COM object pointer without taking
/// ownership of the input reference; returns an owning `ComPtr<T>`.
///
/// # Safety
/// `obj` must be `NULL` or point to a live COM object.
pub unsafe fn query_interface<T: ComInterface>(obj: *mut c_void) -> Result<ComPtr<T>, Hr> {
    if obj.is_null() {
        return Err(Hr::E_POINTER);
    }
    // SAFETY: `obj` is non-null; its first word is its IUnknown vtable.
    let vtbl = unsafe { *(obj as *const *const UnknownVtbl) };
    // SAFETY: reads the QueryInterface slot of the live object's vtable.
    let qi = unsafe { (*vtbl).query_interface }.ok_or(Hr::E_NOINTERFACE)?;
    let mut out: *mut c_void = core::ptr::null_mut();
    // SAFETY: forwards the live object, T's IID and a valid out-pointer.
    let hr = unsafe { qi(obj, &T::IID, &mut out) };
    Hr::check(hr)?;
    // SAFETY: a successful QueryInterface wrote a live `T` reference to `out`.
    match unsafe { ComPtr::<T>::from_raw(out) } {
        Some(p) => Ok(p),
        None => Err(Hr::E_POINTER),
    }
}

/// Creates a D3D11 texture on `dev` and returns an owning reference.
///
/// # Safety
/// `dev` must point to a live `ID3D11Device1`; `desc` must describe a valid
/// texture and `dev` must outlive the call (crate-internal helper; every
/// caller obtained `dev` from a live `TRITON_DEVICE`).
pub(crate) unsafe fn create_texture2d(
    dev: *mut tr::ID3D11Device1,
    desc: &tr::D3D11_TEXTURE2D_DESC,
) -> Result<ComPtr<D3d11Texture2D>, Hr> {
    if dev.is_null() {
        return Err(Hr::E_FAIL);
    }
    // SAFETY: dev is non-null and a live ID3D11Device1; desc is valid and the
    // out-pointer is stack storage. Reads the CreateTexture2D slot, invokes
    // it and takes ownership of the returned COM reference on success.
    unsafe {
        let create = (*(*dev).lpVtbl).CreateTexture2D.ok_or(Hr::E_FAIL)?;
        let mut out: *mut tr::ID3D11Texture2D = core::ptr::null_mut();
        let hr = create(dev, desc, core::ptr::null_mut(), &mut out);
        Hr::check(hr)?;
        ComPtr::<D3d11Texture2D>::from_raw(out as *mut c_void).ok_or(Hr::E_FAIL)
    }
}

/// Queries `ID3D11Texture2D` on a live `ID3D11Resource` pointer, returning an
/// owning reference (used for presenter surfaces before calling `GetDesc`).
///
/// # Safety
/// `res` must be `NULL` or point to a live COM resource pointer
/// (`ID3D11Resource`); `NULL` is rejected by `query_interface`.
pub(crate) unsafe fn texture2d_from_resource(
    res: *mut tr::ID3D11Resource,
) -> Result<ComPtr<D3d11Texture2D>, Hr> {
    // SAFETY: res is NULL or a live COM resource pointer; a successful
    // QueryInterface returns an owned reference.
    unsafe { query_interface::<D3d11Texture2D>(res as *mut c_void) }
}

/// Reads `ID3D11Texture2D::GetDesc` from an owning reference; `None` when the
/// texture's vtable does not expose the slot.
///
/// `tex` must hold a live `ID3D11Texture2D` (crate-internal helper).
pub(crate) fn texture2d_desc(tex: &ComPtr<D3d11Texture2D>) -> Option<tr::D3D11_TEXTURE2D_DESC> {
    // SAFETY: tex holds a live texture; GetDesc writes into a zeroed local
    // out-struct.
    unsafe {
        let get_desc = tex.as_vtbl().GetDesc?;
        let mut d: tr::D3D11_TEXTURE2D_DESC = core::mem::zeroed();
        get_desc(tex.raw() as *mut tr::ID3D11Texture2D, &mut d);
        Some(d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicU32, Ordering};

    #[repr(C)]
    struct FakeObject {
        vtbl: *const UnknownVtbl,
        refs: AtomicU32,
    }

    unsafe extern "system" fn fake_query_interface(
        this: *mut c_void,
        _iid: *const Guid,
        out: *mut *mut c_void,
    ) -> HRESULT {
        // SAFETY: the test passes a live FakeObject pointer in `this`.
        let obj = unsafe { &*(this as *const FakeObject) };
        obj.refs.fetch_add(1, Ordering::SeqCst);
        // SAFETY: `out` is a valid out-pointer in the test helper calls.
        unsafe {
            *out = this;
        }
        winapi::S_OK
    }

    unsafe extern "system" fn fake_add_ref(this: *mut c_void) -> u32 {
        // SAFETY: the test passes a live FakeObject pointer in `this`.
        let obj = unsafe { &*(this as *const FakeObject) };
        obj.refs.fetch_add(1, Ordering::SeqCst) + 1
    }

    unsafe extern "system" fn fake_release(this: *mut c_void) -> u32 {
        // SAFETY: the test passes a live FakeObject pointer in `this`.
        let obj = unsafe { &*(this as *const FakeObject) };
        obj.refs.fetch_sub(1, Ordering::SeqCst)
    }

    static FAKE_VTBL: UnknownVtbl = UnknownVtbl {
        query_interface: Some(fake_query_interface),
        add_ref: Some(fake_add_ref),
        release: Some(fake_release),
    };

    fn new_fake(refs: u32) -> Box<FakeObject> {
        Box::new(FakeObject {
            vtbl: &FAKE_VTBL,
            refs: AtomicU32::new(refs),
        })
    }

    fn fake_ptr(obj: &FakeObject) -> *mut c_void {
        obj as *const FakeObject as *mut c_void
    }

    #[test]
    fn com_ptr_from_raw_rejects_null() {
        // SAFETY: null is rejected before constructing a ComPtr.
        assert!(unsafe { ComPtr::<Unknown>::from_raw(core::ptr::null_mut()) }.is_none());
        // SAFETY: query_interface on null returns E_POINTER without deref.
        assert_eq!(
            unsafe { query_interface::<Unknown>(core::ptr::null_mut()) }.err(),
            Some(Hr::E_POINTER)
        );
    }

    #[test]
    fn com_ptr_add_ref_from_raw_balances_release() {
        let obj = new_fake(1);
        let ptr = fake_ptr(&obj);
        // SAFETY: `ptr` points at a live FakeObject with refcount 1.
        let cloned = unsafe { ComPtr::<Unknown>::add_ref_from_raw(ptr) }.unwrap();
        assert_eq!(obj.refs.load(Ordering::SeqCst), 2);
        drop(cloned);
        assert_eq!(obj.refs.load(Ordering::SeqCst), 1);
        // SAFETY: drops the original reference.
        let orig = unsafe { ComPtr::<Unknown>::from_raw(ptr) }.unwrap();
        drop(orig);
        assert_eq!(obj.refs.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn com_ptr_drop_releases_exactly_one_reference() {
        let obj = new_fake(1);
        let ptr = fake_ptr(&obj);
        // SAFETY: ptr points at a live FakeObject with a valid IUnknown vtable.
        let c = unsafe { ComPtr::<Unknown>::from_raw(ptr) }.unwrap();
        assert_eq!(obj.refs.load(Ordering::SeqCst), 1);
        drop(c);
        assert_eq!(obj.refs.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn com_ptr_into_raw_hands_back_ownership_without_release() {
        let obj = new_fake(1);
        let ptr = fake_ptr(&obj);
        // SAFETY: ptr points at a live FakeObject.
        let c = unsafe { ComPtr::<Unknown>::from_raw(ptr) }.unwrap();
        let raw = c.into_raw();
        assert_eq!(raw, ptr);
        assert_eq!(obj.refs.load(Ordering::SeqCst), 1);
        // Re-wrapping the handed-back pointer releases it on drop.
        // SAFETY: raw is the live FakeObject reference handed back above.
        let again = unsafe { ComPtr::<Unknown>::from_raw(raw) }.unwrap();
        drop(again);
        assert_eq!(obj.refs.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn com_ptr_query_interface_returns_owned_reference() {
        let obj = new_fake(1);
        let ptr = fake_ptr(&obj);
        // SAFETY: ptr points at a live FakeObject.
        let c = unsafe { ComPtr::<Unknown>::from_raw(ptr) }.unwrap();
        // SAFETY: c holds a live object; QI returns one more reference.
        let q = unsafe { c.query_interface::<Unknown>() }.unwrap();
        assert_eq!(obj.refs.load(Ordering::SeqCst), 2);
        drop(q);
        assert_eq!(obj.refs.load(Ordering::SeqCst), 1);
        drop(c);
        assert_eq!(obj.refs.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn d3d11_interface_iids_match_windows_headers() {
        assert_eq!(
            D3d11Texture2D::IID,
            winapi::guid(
                0x6f15_aaf2,
                0xd208,
                0x4e89,
                [0x9a, 0xb4, 0x48, 0x95, 0x35, 0xd3, 0x4f, 0x9c]
            )
        );
        assert_eq!(
            D3d11Device5::IID,
            winapi::guid(
                0x8ffd_e202,
                0xa0e7,
                0x45df,
                [0x9e, 0x01, 0xe8, 0x37, 0x80, 0x1b, 0x5e, 0xa0]
            )
        );
        assert_eq!(
            D3d11Fence::IID,
            winapi::guid(
                0xaffd_e9d1,
                0x1df7,
                0x4bb7,
                [0x8a, 0x34, 0x0f, 0x46, 0x25, 0x1d, 0xab, 0x80]
            )
        );
    }
}
