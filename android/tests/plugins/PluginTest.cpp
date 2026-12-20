#include <jni.h>
#include "CKAll.h"
#include "PluginCheck.h"
#include <cstdio>

namespace {
CKGUID readerGuid;

CKPluginInfo *ConflictingComponent(int) {
    static CKPluginInfo info;
    info.m_Type = CKPLUGIN_EXTENSION_DLL;
    info.m_GUID = readerGuid;
    return &info;
}

const char *CheckPaths(CKContext *context) {
    auto *paths = context->GetPathManager();
    XString temp = paths->GetVirtoolsTemporaryFolder();
    if (temp.Empty()) return "No CK2 temporary directory";
    XString content = temp, saves = temp;
    content << "/project";
    saves << "/saves";
    if (!VxMakeDirectory(content.CStr()) || !VxMakeDirectory(saves.CStr())) return "Cannot create test roots";
    paths->SetProjectRoots(content.CStr(), saves.CStr());
    XString database[2];
    const char *directories[] = {"A", "B"};
    for (int i = 0; i < 2; ++i) {
        XString dir = content;
        dir << "/" << directories[i];
        if (!VxMakeDirectory(dir.CStr()) || !paths->ChangeProjectDirectory(dir.CStr()) ||
            !paths->ResolveSavePath("data.tdb", database[i])) return "Database path failed";
    }
    if (database[0] == database[1]) return "Working directories shared a database";
    XString cmo = content;
    cmo << "/A/scene.cmo";
    context->SetLastCmoLoaded(cmo.Str());
    const char *resources[][2] = {{"project/A/local.wav", "local.wav"}, {"embedded.wav", "embedded.wav"}};
    for (const auto &resource : resources) {
        XString file = temp;
        file << "/" << resource[0];
        FILE *out = fopen(file.CStr(), "wb");
        if (!out) return "Cannot create resource";
        fclose(out);
        XString relative = resource[1];
        if (paths->ResolveFileName(relative, SOUND_PATH_IDX) != CK_OK || relative != file)
            return "CMO or temporary resource not found";
    }
    return nullptr;
}

const char *CheckSoundDeletion(CKContext *context) {
    auto *audio = static_cast<CKSoundManager *>(context->GetManagerByGuid(SOUND_MANAGER_GUID));
    if (!audio) return "Sound manager missing";
    CKWaveFormat format = {1, 1, 44100, 88200, 2, 16, 0};
    auto *source = audio->CreateSource(CK_WAVESOUND_BACKGROUND, &format, 1024, FALSE);
    if (!source) return "Cannot create sound source";
    // A second instance is suppressed while the first is still registered.
    const char *failure = nullptr;
    if (!audio->CreateMinion(source)) {
        failure = "Cannot duplicate sound source";
    } else {
        auto *object = context->CreateObject(CKCID_DATAARRAY);
        if (!object || context->DestroyObject(object) != CK_OK)
            failure = "Cannot delete test object";
        else if (audio->CreateMinion(source, 1000.0f))
            failure = "Deleting an object cleared unrelated sounds";
    }
    audio->ReleaseMinions();
    audio->ReleaseSource(source);
    return failure;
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
    } else {
        if (manager->RegisterPlugin((CKSTRING)"libSdlSoundManager.so") != CK_OK)
            return "Unable to register the SDK sound manager";
        CKContext *context = nullptr;
        if (CKCreateContext(&context, nullptr, 0, 0) != CK_OK) return "Cannot create path test context";
        const char *failure = CheckPaths(context);
        if (!failure) failure = CheckSoundDeletion(context);
        CKCloseContext(context);
        return failure;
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
