#include <jni.h>
#include "CKAll.h"
#include "PluginCheck.h"

namespace {
CKGUID readerGuid;

CKPluginInfo *ConflictingComponent(int) {
    static CKPluginInfo info;
    info.m_Type = CKPLUGIN_EXTENSION_DLL;
    info.m_GUID = readerGuid;
    return &info;
}

const char *CheckStartup(bool conflict) {
    auto *manager = CKGetPluginManager();
    if (manager->GetPluginDllCount() || manager->GetPluginCount(CKPLUGIN_MOVIE_READER))
        return "Registration survived shutdown";
    if (manager->RegisterPlugin((CKSTRING)"libAVIReader.so") != CK_OK ||
        manager->GetPluginCount(CKPLUGIN_MOVIE_READER) != 1 || !CheckPluginRegistry(manager))
        return "Unable to register the SDK movie reader";
    auto *reader = manager->GetPluginInfo(CKPLUGIN_MOVIE_READER, 0);
    readerGuid = reader->m_PluginInfo.m_GUID;
    if (manager->FindComponent(readerGuid) != reader) return "Reader lookup failed";
    if (conflict) {
        if (manager->RegisterStaticPlugin((CKSTRING)"Conflict", nullptr, ConflictingComponent) != CK_OK)
            return "Unable to set up conflicting component";
        if (CheckPluginRegistry(manager)) return "Duplicate component was accepted";
    }
    return nullptr;
}
}

extern "C" JNIEXPORT jstring JNICALL
Java_org_nemo2_plugintest_PluginTest_checkStartup(JNIEnv *env, jclass, jboolean conflict) {
    if (CKStartUp() != CK_OK) return env->NewStringUTF("CKStartUp failed");
    const char *failure = CheckStartup(conflict);
    CKShutdown();
    return failure ? env->NewStringUTF(failure) : nullptr;
}
