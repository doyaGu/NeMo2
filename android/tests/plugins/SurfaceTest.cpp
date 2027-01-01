#include <jni.h>
#include "CKAll.h"
#include "NemoAndroid.h"

// Only the first view loads this scene. All callbacks run on the SDL thread.
static CKInputManager *input;
static CK_ID renderId;
static bool rejectNext;
static int attempts;

static bool Create(CKContext *context, void **state) {
    if (input) return false;
    input = static_cast<CKInputManager *>(context->GetManagerByGuid(INPUT_MANAGER_GUID));
    *state = context;
    return input != NULL;
}

static bool Attach(CKContext *context, CKRenderContext *render, void *state) {
    ++attempts;
    if (!renderId) renderId = render->GetID();
    if (context != state || render->GetID() != renderId) return false;
    if (rejectNext) {
        rejectNext = false;
        return false;
    }
    return true;
}

static void Destroy(CKContext *, void *) {
    input = NULL;
    renderId = 0;
    rejectNext = false;
}

extern "C" __attribute__((visibility("default"))) const NemoScene *NemoGetSceneAPI() {
    static const NemoScene scene = {
        sizeof(NemoScene), NEMO_SCENE_VERSION, Create, Attach, NULL, NULL, NULL, Destroy
    };
    return &scene;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_org_nemo2_plugintest_SurfaceTest_rejectNextAttach(JNIEnv *, jclass) {
    attempts = 0;
    rejectNext = true;
    // Poll before the new viewport clears pending input.
    return input && input->PreProcess() == CK_OK && input->GetNumberOfKeyInBuffer() == 0;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_org_nemo2_plugintest_SurfaceTest_resumed(JNIEnv *, jclass) {
    return attempts == 2 && input && input->GetNumberOfKeyInBuffer() == 1;
}
