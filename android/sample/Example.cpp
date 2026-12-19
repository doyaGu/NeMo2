#include "NemoAndroid.h"
#include "SceneUtil.h"
#include "CKMessage.h"
#include "CKMessageManager.h"
#include "CKParameter.h"
#include <math.h>
#include <string.h>

namespace {
struct Orbit {
    CKCamera *camera = nullptr;
    CKMessageType textInput = -1;
    int pointer = -1;
    float angle = 0.65f;
    float lastX = 0;
    float distance = 6.8f;
};

void UpdatePose(Orbit &orbit) {
    VxVector pos(orbit.distance * sinf(orbit.angle), orbit.distance * .5f, -orbit.distance * cosf(orbit.angle));
    VxVector center(0, .5f, 0);
    orbit.camera->SetPosition(&pos);
    orbit.camera->LookAt(&center);
}

bool Create(CKContext *context, void **state) {
    *state = new Orbit;
    return true;
}

bool Attach(CKContext *context, CKRenderContext *render, void *state) {
    Orbit &orbit = *static_cast<Orbit *>(state);
    SceneContext sc;
    sc.Context = context;
    sc.RenderContext = render;
    sc.Width = render->GetWidth();
    sc.Height = render->GetHeight();
    SceneSetBackgroundColor(sc, 0xff121e32);
    SceneSetAmbient(sc, 0xff686f80);
    if (!orbit.camera) {
        auto *tile = SceneCreateCheckerTexture(sc, "Tiles", 256, 256, 32, 0xff1d5269, 0xff28768a);
        auto *base = SceneCreateMaterial(sc, "Base", VxColor(1.f, 1.f, 1.f, 1.f), tile);
        auto *gold = SceneCreateMaterial(sc, "Gold", VxColor(1.0f, 0.57f, 0.15f, 1.f));
        auto *blue = SceneCreateMaterial(sc, "Ice", VxColor(0.45f, 0.89f, 1.0f, 1.f));
        if (!tile || !base || !gold || !blue) return false;
        if (!SceneCreateEntity(sc, "Platform", SceneCreateBoxMesh(sc, "Tiles", VxVector(5, .35f, 5), base),
                               VxVector(0, -.2f, 0)) ||
            !SceneCreateEntity(sc, "Planet", SceneCreateSphereMesh(sc, "Globe", 1, 32, 48, gold),
                               VxVector(-.55f, 1, 0)) ||
            !SceneCreateEntity(sc, "Block", SceneCreateBoxMesh(sc, "Cube", VxVector(1, 1, 1), blue),
                               VxVector(1.1f, .5f, -.55f))) return false;
        SceneCreateLight(sc, "Sun", VX_LIGHTDIREC, VxColor(1.f, 1.f, 1.f, 1.f), VxVector(-3, 6, -4),
                         VxVector(.3f, -.85f, .4f), 50.f);
        orbit.camera = SceneCreateCamera(sc, "Orbit", VxVector(5, 4, -5), VxVector(0, .5f, 0), 55);
        if (!orbit.camera) return false;
        orbit.textInput = context->GetMessageManager()->AddMessageType((CKSTRING)"OnTextInput");
        orbit.camera->SetAsWaitingForMessages(TRUE);
    }
    orbit.camera->SetAspectRatio(sc.Width, sc.Height);
    orbit.distance = 6.8f * fmaxf(1.f, float(sc.Width) / sc.Height * .75f);
    UpdatePose(orbit);
    render->AttachViewpointToCamera(orbit.camera);
    return true;
}

void Touch(void *state, int action, int pointer, float x, float) {
    auto &orbit = *static_cast<Orbit *>(state);
    if (action == 0 && orbit.pointer < 0) {
        orbit.pointer = pointer;
        orbit.lastX = x;
    } else if (action == 2 && orbit.pointer == pointer) {
        orbit.angle += (x - orbit.lastX) * .008f;
        orbit.lastX = x;
    } else if (action == 3 || (action == 1 && orbit.pointer == pointer)) {
        orbit.pointer = -1;
    }
}

void Frame(CKContext *, CKRenderContext *, void *state, float dt) {
    auto &orbit = *static_cast<Orbit *>(state);
    for (int i = 0; i < orbit.camera->GetLastFrameMessageCount(); ++i) {
        auto *message = orbit.camera->GetLastFrameMessage(i);
        if (!message || message->GetMsgType() != orbit.textInput) continue;
        auto *value = message->GetParameter(0);
        if (!value || value->GetGUID() != CKPGUID_STRING) continue;
        auto *name = static_cast<CKSTRING>(value->GetReadDataPtr(FALSE));
        if (name && *name) orbit.camera->SetName(name);
    }
    if (orbit.pointer < 0) orbit.angle += dt * .32f;
    UpdatePose(orbit);
}

void Destroy(CKContext *, void *state) {
    delete static_cast<Orbit *>(state);
}
}

extern "C" __attribute__((visibility("default"))) const NemoScene *NemoGetSceneAPI() {
    static const NemoScene api = {sizeof(NemoScene), NEMO_SCENE_VERSION, Create, Attach, Touch, Frame, nullptr, Destroy};
    return &api;
}

extern "C" __attribute__((visibility("default"))) const NemoCheckpoint *NemoGetCheckpointAPI() {
    static const NemoCheckpoint api = {
        sizeof(NemoCheckpoint), NEMO_CHECKPOINT_VERSION, 1, sizeof(float),
        [](CKContext *, void *data, void *output) {
            memcpy(output, &static_cast<Orbit *>(data)->angle, sizeof(float));
            return true;
        },
        [](CKContext *, void *data, const void *input) {
            float angle;
            memcpy(&angle, input, sizeof(float));
            if (!isfinite(angle)) return false;
            auto &orbit = *static_cast<Orbit *>(data);
            orbit.angle = angle;
            UpdatePose(orbit);
            return true;
        }
    };
    return &api;
}
