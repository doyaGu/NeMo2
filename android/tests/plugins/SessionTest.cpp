#include <jni.h>
#include "CKAll.h"
#include "NemoAndroid.h"
#include "VxFPUControlWord.h"

// The input callback reads the previous frame's precision. Only the scene
// callback writes it, so selecting the view too late cannot pass this test.
static XWORD nextPrecision;

static bool Create(CKContext *context, void **state) {
    *state = context;
    return (VxGetFPUControlWord() & 0x0300) == 0;
}

static bool Attach(CKContext *context, CKRenderContext *render, void *state) {
    return context == state && render->GetCKContext() == context && render->GetWindowHandle();
}

static void Frame(CKContext *, CKRenderContext *, void *, float) {
    VxSetFPUControlWord((VxGetFPUControlWord() & ~0x0300) | nextPrecision);
}

extern "C" __attribute__((visibility("default"))) const NemoScene *NemoGetSceneAPI() {
    static const NemoScene scene = {
        sizeof(NemoScene), NEMO_SCENE_VERSION, Create, Attach, NULL, Frame, NULL, NULL
    };
    return &scene;
}

extern "C" JNIEXPORT jint JNICALL
Java_org_nemo2_plugintest_SessionTest_requestPrecision(JNIEnv *, jclass, jint bits) {
    nextPrecision = bits == 53 ? 0x0200 : 0x0300;
    switch (VxGetFPUControlWord() & 0x0300) {
    case 0x0000: return 24;
    case 0x0200: return 53;
    case 0x0300: return 64;
    default: return -1;
    }
}
