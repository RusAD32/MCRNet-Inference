#pragma once
#if defined(_WIN32)
#ifndef NOMINMAX
 #define NOMINMAX
#endif
#include <windows.h>

namespace dereverb
{
int directMLAdapterIndex() noexcept;

inline bool isRunningUnderWine() noexcept
{
    const auto ntdll = GetModuleHandleW (L"ntdll.dll");
    return ntdll != nullptr && GetProcAddress (ntdll, "wine_get_version") != nullptr;
}
}
#endif
