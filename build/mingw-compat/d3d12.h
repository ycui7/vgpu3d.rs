/* SPDX-License-Identifier: LicenseRef-MITNC-1.1 */
/* Compatibility shim: MinGW d3d12.h defines 1-arg aggregate-return COBJMACROS,
 * whereas Triton DDI (tritonPresent12.c et al.) calls the MSVC/WDK 2-arg out-pointer form. */
#pragma once
#include_next <d3d12.h>
#ifdef COBJMACROS
#undef ID3D12Resource_GetDesc
#define ID3D12Resource_GetDesc(This, pDesc) ((This)->lpVtbl->GetDesc((This), (pDesc)))
#undef ID3D12Heap_GetDesc
#define ID3D12Heap_GetDesc(This, pDesc) ((This)->lpVtbl->GetDesc((This), (pDesc)))
#undef ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart
#define ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(This, pOut) ((This)->lpVtbl->GetCPUDescriptorHandleForHeapStart((This), (pOut)))
#undef ID3D12DescriptorHeap_GetGPUDescriptorHandleForHeapStart
#define ID3D12DescriptorHeap_GetGPUDescriptorHandleForHeapStart(This, pOut) ((This)->lpVtbl->GetGPUDescriptorHandleForHeapStart((This), (pOut)))
#undef ID3D12Device_GetResourceAllocationInfo
#define ID3D12Device_GetResourceAllocationInfo(This, pOut, visibleMask, numResourceDescs, pResourceDescs) \
    ((This)->lpVtbl->GetResourceAllocationInfo((This), (pOut), (visibleMask), (numResourceDescs), (pResourceDescs)))
#endif
