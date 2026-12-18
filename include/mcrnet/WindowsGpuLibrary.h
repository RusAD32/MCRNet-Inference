#pragma once
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <string>

namespace dereverb {
// A VST lives beside its private runtimes, not beside the DAW executable. Load
// optional GPU libraries from that module directory, without changing the
// process-wide DLL search path. The normal vendor PATH remains available for
// transitive CUDA/cuDNN dependencies. Called only on explicit GPU activation.
inline HMODULE loadOptionalGpuLibrary(const wchar_t* name)
{
    HMODULE owner=nullptr;
    if(GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                         GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                         reinterpret_cast<LPCWSTR>(&loadOptionalGpuLibrary),&owner)) {
        wchar_t path[32768]{};
        const auto size=GetModuleFileNameW(owner,path,32768);
        if(size && size<32768) {
            std::wstring directory(path,size);
            const auto slash=directory.find_last_of(L"\\/");
            if(slash!=std::wstring::npos) {
                const auto full=directory.substr(0,slash+1)+name;
                if(GetFileAttributesW(full.c_str())!=INVALID_FILE_ATTRIBUTES)
                    return LoadLibraryExW(full.c_str(),nullptr,
                        LOAD_WITH_ALTERED_SEARCH_PATH);
            }
        }
    }
    // Vendor installations can also expose runtimes through PATH.
    return LoadLibraryW(name);
}
}
#endif
