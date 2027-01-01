#pragma once

#include <stdint.h>

class CKContext;
class CKRenderContext;

// Application callbacks run on the SDL thread. A render context is valid
// only between attach and detach. The scene and user state outlive surfaces.
struct NemoScene {
    uint32_t size;
    uint32_t version;
    bool (*create)(CKContext *, void **);
    bool (*attach)(CKContext *, CKRenderContext *, void *);
    void (*touch)(void *, int action, int pointer, float x, float y);
    void (*frame)(CKContext *, CKRenderContext *, void *, float seconds);
    void (*detach)(CKContext *, CKRenderContext *, void *);
    void (*destroy)(CKContext *, void *);
};

constexpr uint32_t NEMO_SCENE_VERSION = 1;
using NemoGetScene = const NemoScene *(*)();

// Optional APK-supplied composition hook. No code is loaded from project data.
class CKLevel;
enum NemoProjectAction {
    NEMO_PROJECT_CONTINUE,
    NEMO_PROJECT_EXIT,
    NEMO_PROJECT_RESTART,
    NEMO_PROJECT_LOAD,
};

struct NemoProjectSetting {
    const char *section;
    const char *name;
    const char *type;
    bool hasValue;
    char value[256];
};

// The host calls project hooks on the SDL thread. Returned paths are copied
// immediately. Session state is destroyed before its CKContext.
struct NemoProjectHooks {
    const char *const *plugins; // Null-terminated APK library names.
    bool (*create)(CKContext *, CKRenderContext *, const char *file, const char *saves, void **);
    void (*destroy)(void *);
    NemoProjectAction (*poll)(void *, const char **file);
    int (*settingCount)(void *);
    bool (*readSetting)(void *, int index, NemoProjectSetting *);
    bool (*writeSetting)(void *, int index, const char *value);
};

struct NemoProject {
    uint32_t size;
    uint32_t version;
    bool (*beforeLaunch)(CKLevel *, const char *filename);
    const NemoProjectHooks *hooks;
};
constexpr uint32_t NEMO_PROJECT_VERSION = 1;
using NemoGetProject = const NemoProject *(*)();

// Optional app-defined, fixed-size scene state. Only register this when the
// scene can rebuild all its own state. Persist IDs and values, never pointers.
struct NemoCheckpoint {
    uint32_t size;
    uint32_t version;
    uint32_t schema;
    uint32_t bytes;
    bool (*capture)(CKContext *, void *, void *output);
    bool (*restore)(CKContext *, void *, const void *input);
};
constexpr uint32_t NEMO_CHECKPOINT_VERSION = 1;
using NemoGetCheckpoint = const NemoCheckpoint *(*)();
