#pragma once

#include "CKPluginManager.h"
#include <SDL3/SDL_error.h>

// The APK owns CK startup. Reject ambiguous components before creating the
// first context. CK2 handles behavior versions and releases plugins on shutdown.
inline bool CheckPluginRegistry(CKPluginManager *manager) {
    for (int c = 0; c < manager->GetCategoryCount(); ++c) {
        for (int i = 0; i < manager->GetPluginCount(c); ++i) {
            auto *entry = manager->GetPluginInfo(c, i);
            auto *dll = manager->GetPluginDllInfo(entry->m_PluginDllIndex);
            if (entry->m_ReadersInfo && !entry->m_ReadersInfo->m_GetReaderFct)
                return SDL_SetError("%s missing CKGetReader", dll->m_DllFileName.CStr());

            const CKGUID guid = entry->m_PluginInfo.m_GUID;
            // Older behavior collections identify their prototypes individually.
            if (guid == CKGUID() && c == CKPLUGIN_BEHAVIOR_DLL) continue;
            if (guid == CKGUID())
                return SDL_SetError("%s has an empty component GUID", dll->m_DllFileName.CStr());
            auto *first = manager->FindComponent(guid);
            if (first != entry)
                return SDL_SetError("Duplicate component %08x:%08x in %s and %s", unsigned(guid.d1),
                    unsigned(guid.d2), manager->GetPluginDllInfo(first->m_PluginDllIndex)->m_DllFileName.CStr(),
                    dll->m_DllFileName.CStr());
        }
    }
    return true;
}
