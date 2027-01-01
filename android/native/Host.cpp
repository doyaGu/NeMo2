#include "NemoAndroid.h"
#include <jni.h>
#include <android/native_window_jni.h>
#include <android/log.h>
#include <SDL3/SDL.h>
#include "CKAll.h"
#include "VxFPUControlWord.h"
#include "CKSdlGpuRasterizer.h"
#include "PluginCheck.h"
#include "CKInputManager.h"
#include "CKDebugContext.h"
#include "CKBehaviorLink.h"
#ifdef NEMO_SDL_SOUND
#include "SdlSoundManager.h"
#endif
#include <math.h>
#include <stdlib.h>
#include <limits.h>
#ifdef NEMO_TT_INTERFACE
#include "InterfaceManager.h"
#include "VxConfiguration.h"
#endif

#ifdef NEMO_BUILTIN_READER
int CKGet_NemoLoader_PluginInfoCount();
CKPluginInfo *CKGet_NemoLoader_PluginInfo(int);
CKDataReader *CKGet_NemoLoader_Reader(int);
#endif

namespace {
// All entry points are serialized on the same SDL thread, including destruction.
int users = 0;
unsigned int nextSession = 0;

// CK paths and text use UTF-8, whereas JNI's *UTF functions use modified UTF-8.
bool ReadJavaText(JNIEnv *env, jstring input, XString &result) {
    const jsize length = env->GetStringLength(input);
    if (!length) {
        result.Clear();
        return true;
    }
    const jchar *chars = env->GetStringChars(input, nullptr);
    if (!chars) return false;
    char *utf8 = SDL_iconv_string("UTF-8", "UTF-16LE", reinterpret_cast<const char *>(chars),
                                  length * sizeof(jchar));
    env->ReleaseStringChars(input, chars);
    result = utf8;
    SDL_free(utf8);
    return !result.Empty();
}

jstring JavaText(JNIEnv *env, const char *text) {
    XArray<jchar> result;
    result.Resize(int(SDL_strlen(text)) + 1);
    int count = 0;
    while (*text) {
        Uint32 point = SDL_StepUTF8(&text, nullptr);
        if (point >= 0x10000) {
            point -= 0x10000;
            result[count++] = jchar(0xd800 + (point >> 10));
            point = 0xdc00 + (point & 0x3ff);
        }
        result[count++] = jchar(point);
    }
    return env->NewString(result.Begin(), count);
}

void SetJavaText(JNIEnv *env, jobjectArray strings, jsize index, const char *text) {
    if (!text) return;
    jstring value = JavaText(env, text);
    env->SetObjectArrayElement(strings, index, value);
    env->DeleteLocalRef(value);
}

struct Diagnostics {
    char messages[32][256]{};
    int next = 0;
    CK_ID recent[48]{};
    int cursor = 0;

    void Record(const char *message) {
        if (!SDL_strcmp(messages[(next + 31) % 32], message)) return;
        SDL_strlcpy(messages[next], message, sizeof(messages[next]));
        next = (next + 1) % 32;
    }

    void Frame(CKContext *ctx) {
        const auto &executed = ctx->GetBehaviorManager()->m_Behaviors;
        for (int i = SDL_max(0, executed.Size() - 48); i < executed.Size(); ++i) {
            if (!executed[i]) continue;
            recent[cursor] = executed[i]->GetID();
            cursor = (cursor + 1) % 48;
        }
    }

    void Report(CKContext *ctx, XString &report) const {
        report << "Console\n";
        for (int i = 0; i < 32; ++i) {
            auto *line = messages[(next + i) % 32];
            if (*line) report << line << "\n";
        }
        report << "\nRecently executed behaviors\n";
        for (int i = 0; i < 48; ++i) {
            CK_ID id = recent[(cursor + i) % 48];
            auto *obj = id ? CKBehavior::Cast(ctx->GetObject(id)) : nullptr;
            if (!obj) continue;
            auto *parent = obj->GetParent();
            if (parent && parent->GetName()) report << parent->GetName() << " / ";
            report << "#" << int(id) << "  " << (obj->GetName() ? obj->GetName() : "-") << "\n";
            if (report.Length() > 24000) break;
        }
    }
};

CKERROR Log(CKUICallbackStruct &event, void *data) {
    if (event.Reason == CKUIM_OUTTOCONSOLE && event.ConsoleString) {
        if (data) static_cast<Diagnostics *>(data)->Record(event.ConsoleString);
        __android_log_print(ANDROID_LOG_INFO, "NeMo2.CK", "%s", event.ConsoleString);
    }
    return CK_OK;
}

bool RegisterModules() {
    auto *manager = CKGetPluginManager();
#ifdef NEMO_BUILTIN_READER
    CKERROR reader = manager->RegisterStaticPlugin((CKSTRING)"VirtoolsLoader",
        CKGet_NemoLoader_PluginInfoCount, CKGet_NemoLoader_PluginInfo, CKGet_NemoLoader_Reader);
    if (reader != CK_OK) return SDL_SetError("VirtoolsLoader registration failed (%d)", int(reader));
#endif
    static const char *const modules[] = {
#include "Modules.inc"
    };
    for (const char *name : modules) {
        CKERROR error = manager->RegisterPlugin(const_cast<CKSTRING>(name));
        if (error != CK_OK) return SDL_SetError("Plugin %s failed (%d)", name, int(error));
    }
    if (!CheckPluginRegistry(manager)) return false;
    SDL_ClearError();
    return true;
}

bool Start() {
    SDL_SetHint(SDL_HINT_VIDEO_ALLOW_SCREENSAVER, "1");
    SDL_SetHint(SDL_HINT_TOUCH_MOUSE_EVENTS, "0");
    SDL_SetHint(SDL_HINT_GPU_DRIVER, "vulkan");
    if (!SDL_Init(SDL_INIT_VIDEO)) return false;
    CKERROR startup = CKStartUp();
    XString reason;
    if (startup == CK_OK) {
        if (RegisterModules()) return true;
        reason = SDL_GetError();
        CKShutdown();
    } else reason << "CKStartUp failed (" << int(startup) << ")";
    SDL_Quit();
    return SDL_SetError("%s", reason.Empty() ? "Module registration failed" : reason.CStr());
}

struct Session {
    Diagnostics diagnostics;
    const unsigned int serial = ++nextSession;
    XWORD controlWord = VxGetFPUControlWord();
    SDL_Window *window = nullptr;
    int windowFormat = 0;
    CKSdlGpuWindowStatus windowStatus;
    SDL_PropertiesID gpuCache = SDL_CreateProperties();
    CKContext *context = nullptr;
#ifdef NEMO_SDL_SOUND
    SdlSoundManager *audio = nullptr;
#endif
    CKRenderContext *render = nullptr;
    SDL_SharedObject *library = nullptr;
    const NemoScene *api = nullptr;
    const NemoCheckpoint *checkpoint = nullptr;
    void *scene = nullptr;
    bool attached = false;
    bool preview = false;
    bool active = false;
    int mouse = -1;
    int hoverFrames = 0;
    bool pendingRelease = false;
    VxVector center{0, 0, 0};
    float radius = 0.f, zoom = 1.f, yaw = .65f, pitch = .4f;
    float lastX = 0, lastY = 0;
    Uint64 lastTick = 0;
    CK_ID lastCamera = 0;
    CK_ID breakpoint = 0;
    int stopAt = 1, hits = 0;
    int step = 0;
    XString nextProject;

#ifdef NEMO_TT_INTERFACE
    struct Setting {
        XString section, key;
        CKGUID type;
        bool missing;

        const char *Kind() const {
            if (type == CKPGUID_STRING) return "string";
            if (type == CKPGUID_FLOAT) return "float";
            if (type == CKPGUID_BOOL) return "bool";
            return "int";
        }
    };
    XClassArray<Setting> settings;

    static void ObserveSetting(void *user, const char *section, const char *key, CKGUID type, bool found) {
        auto &items = static_cast<Session *>(user)->settings;
        for (int i = 0; i < items.Size(); ++i) {
            auto &item = items[i];
            if (item.type == type && item.section.Compare(section) == 0 && item.key.Compare(key) == 0) {
                item.missing = !found;
                return;
            }
        }
        if (items.Size() < 128 && *key) items.PushBack(Setting{XString(section), XString(key), type, !found});
    }

    const char *SettingsFile() {
        auto *tt = InterfaceManager::GetManager(context);
        return tt ? tt->GetRegistryFile() : nullptr;
    }
#endif

    // Step into, over or out relative to the current behavior depth. A stopped
    // instance leaves its in-progress frame intact and returns to the scheduler.
    int Process() {
        CKDebugContext *debug = context->GetDebugContext();
        if (!step && !breakpoint && !debug->InDebug) return context->Process();
        int depth = debug->InDebug ? debug->BehaviorStack.GetCount() : 0;
        if (!debug->InDebug) {
            CKERROR start = context->ProcessDebugStartRealtime();
            if (start != CK_OK) return start;
        }
        int mode = step;
        step = 0;
        for (int i = 0; i < 250000; ++i) {
            auto *previous = debug->CurrentBehavior;
            if (!context->ProcessDebugStep()) return context->ProcessDebugEnd();
            auto *node = debug->CurrentBehavior;
            if (!node || debug->CurrentBehaviorAction != CKDEBUG_BEHEXECUTE) continue;
            int current = debug->BehaviorStack.GetCount();
            bool stop = mode == 1 || (mode == 2 && current <= depth) || (mode == 3 && current < depth);
            // A graph resumes after each child. Count only entry into the graph.
            if (node != previous && node->GetID() == breakpoint && ++hits == stopAt) stop = true;
            if (stop) return 2;
        }
        return CKERR_INVALIDOPERATION;
    }

    void Cancel() {
        if (!window) return;
        if (api && api->touch && attached) api->touch(scene, 3, -1, 0, 0);
        SDL_Event event{};
        event.type = SDL_EVENT_WINDOW_FOCUS_LOST;
        event.window.windowID = SDL_GetWindowID(window);
        SDL_PushEvent(&event);
        mouse = -1;
        hoverFrames = 0;
        pendingRelease = false;
    }

    // Legacy mouse hit testing often updates the hover target in a behavior
    // before a different behavior reads the button on the next frame.
    void PollPointer() {
        if (mouse < 0 || preview || api) return;
        if (hoverFrames > 0) {
            --hoverFrames;
            return;
        }
        const bool down = hoverFrames == 0;
        if (!down && !pendingRelease) return;
        SDL_Event event{};
        event.type = down ? SDL_EVENT_MOUSE_BUTTON_DOWN : SDL_EVENT_MOUSE_BUTTON_UP;
        event.button.windowID = SDL_GetWindowID(window);
        event.button.button = SDL_BUTTON_LEFT;
        event.button.down = down;
        event.button.clicks = 1;
        event.button.x = lastX;
        event.button.y = lastY;
        SDL_PushEvent(&event);
        if (!down) {
            mouse = -1;
            pendingRelease = false;
            return;
        }
        hoverFrames = -1;
        CKPICKRESULT hit{};
        auto *object = render->Pick(int(lastX), int(lastY), &hit);
        auto *messages = context->GetMessageManager();
        CKMessageType click = messages->AddMessageType((CKSTRING)"OnClick");
        if (auto *target = CKBeObject::Cast(object)) messages->SendMessageSingle(click, target);
        auto *sprite = hit.Sprite ? CKBeObject::Cast(context->GetObject(hit.Sprite)) : nullptr;
        if (sprite && sprite != object) messages->SendMessageSingle(click, sprite);
    }

    int Render() {
        if (windowStatus.Pending && !SDL_QueryGPUFence(windowStatus.Device, windowStatus.Pending)) return 4;
        windowStatus.Redraw = false;
        CKERROR result = render->Render();
        if (result == CK_OK && windowStatus.Redraw) return 4;
        return result;
    }

    bool Play() {
        if (!active && !preview && context->Play() != CK_OK) return false;
        active = true;
        return true;
    }

    void Pause() {
        Cancel();
        if (context && active && !preview) context->Pause();
        active = false;
        lastTick = 0;
    }

    void SuspendView() {
        if (attached) {
            Pause();
            attached = false;
            if (api && api->detach) api->detach(context, render, scene);
        }
        if (context) {
            CKInputManager *input = static_cast<CKInputManager *>(context->GetManagerByGuid(INPUT_MANAGER_GUID));
            if (input) {
                // A null viewport accepts events from every SDL window.
                input->Pause(TRUE);
                input->SetInputViewport(nullptr, VxRect(0, 0, 0, 0), 0, 0);
            }
        }
    }

    bool Detach() {
        if (!window) return true;
        SuspendView();
        if (context) {
            if (render && context->GetRenderManager()->SetRenderContextWindow(render, nullptr) != CK_OK)
                return SDL_SetError("Render device still owns the window");
            context->SetMainWindow(nullptr);
        }
        SDL_DestroyWindow(window);
        window = nullptr;
        return true;
    }

    ~Session() {
        Detach();
        if (render) context->GetRenderManager()->DestroyRenderContext(render);
#ifdef NEMO_TT_INTERFACE
        if (context) {
            if (auto *manager = InterfaceManager::GetManager(context)) {
                manager->SetRegistryObserver(nullptr, nullptr);
                delete manager->GetGameInfo();
                manager->SetGameInfo(nullptr);
            }
        }
#endif
        if (api && api->destroy) api->destroy(context, scene);
        if (context) CKCloseContext(context);
        if (window) SDL_DestroyWindow(window);
        SDL_DestroyProperties(gpuCache);
        if (library) SDL_UnloadObject(library);
        if (--users == 0) {
            CKShutdown();
            SDL_Quit();
        }
    }

    bool SetWindow(ANativeWindow *native, int format, int width, int height) {
        // Compare the holder format. Vulkan can change the native buffer format.
        if (attached && windowFormat == format &&
            SDL_GetPointerProperty(SDL_GetWindowProperties(window),
                                   SDL_PROP_WINDOW_ANDROID_WINDOW_POINTER, nullptr) == native) {
            SuspendView();
            if (SDL_SetWindowSize(window, width, height) && render->Resize(0, 0, width, height) == CK_OK)
                return true;
        }

        if (!Detach()) return false;
        SDL_PropertiesID props = SDL_CreateProperties();
        if (!props) return false;
        SDL_SetPointerProperty(props, "NeMo2.ANativeWindow", native);
        SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_VULKAN_BOOLEAN, true);
        SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_WIDTH_NUMBER, width);
        SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_HEIGHT_NUMBER, height);
        window = SDL_CreateWindowWithProperties(props);
        SDL_DestroyProperties(props);
        windowStatus = {};
        if (!window) return false;
        windowFormat = format;
        SDL_PropertiesID properties = SDL_GetWindowProperties(window);
        SDL_SetPointerProperty(properties, CKSDL_GPU_WINDOW_STATUS_PROPERTY, &windowStatus);
        SDL_SetNumberProperty(properties, "NeMo2.GPUCache", gpuCache);
        if (context) {
            context->SetMainWindow(window);
            CKRECT rect = {0, 0, width, height};
            if (context->GetRenderManager()->SetRenderContextWindow(render, window, &rect) != CK_OK)
                return SDL_SetError("Cannot bind render window %dx%d", width, height);
        }
        return true;
    }

    bool OpenFile(XString &filename) {
        auto *file = context->CreateCKFile();
        if (!file) return false;
        CKERROR error = file->OpenFile(filename.Str(), (CK_LOAD_FLAGS)(CK_LOAD_DEFAULT | CK_LOAD_CHECKDEPENDENCIES));
        if (error == CKERR_PLUGINSMISSING) {
            XString missing("Missing plugin dependencies · ");
            const char *name = SDL_strrchr(filename.CStr(), '/');
            missing << (name ? name + 1 : filename.CStr());
            auto *groups = file->GetMissingPlugins();
            for (int i = 0; i < groups->Size() && missing.Length() < 512; ++i) {
                auto &group = (*groups)[i];
                for (int j = 0; j < group.m_Guids.Size() && missing.Length() < 512; ++j) {
                    if (group.ValidGuids.IsSet(j)) continue;
                    const auto &guid = group.m_Guids[j];
                    char entry[64];
                    auto *category = CKGetPluginManager()->GetCategoryName(group.m_PluginCategory);
                    SDL_snprintf(entry, sizeof(entry), "\n%s (%d)  %08x:%08x", category ? category : "Plugin", group.m_PluginCategory,
                                 unsigned(guid.d1), unsigned(guid.d2));
                    missing << entry;
                }
            }
            context->DeleteCKFile(file);
            return SDL_SetError("%s", missing.CStr());
        }
        if (error == CK_OK) error = file->LoadFileData(nullptr);
        context->DeleteCKFile(file);
        if (error != CK_OK) return SDL_SetError("Load composition (%d)", int(error));
        preview = !context->GetCurrentLevel();
        return true;
    }

    void MeasureModel() {
        VxBbox bounds;
        const auto &entities = context->GetObjectListByType(CKCID_3DENTITY, TRUE);
        for (int i = 0; i < entities.Size(); ++i) {
            auto *entity = static_cast<CK3dEntity *>(entities[i]);
            auto *mesh = entity->GetCurrentMesh();
            if (!mesh || !mesh->GetVertexCount() || !entity->IsVisible()) continue;
            const auto &box = entity->GetBoundingBox(FALSE);
            if (box.IsValid() && isfinite(box.GetHalfSize().Magnitude())) bounds.Merge(box);
        }
        if (!bounds.IsValid()) return;
        float size = bounds.GetHalfSize().Magnitude();
        if (!isfinite(size) || size <= 0.f) return;
        center = bounds.GetCenter();
        radius = size;
        __android_log_print(ANDROID_LOG_DEBUG, "NeMo2", "Preview center (%g, %g, %g) radius %g",
                            center.x, center.y, center.z, radius);
    }

    void PositionPreview(CKCamera *cam) {
        // VxMatrix::Perspective takes the horizontal FOV. Fit the sphere in
        // the smaller half-angle, keeping the user's zoom across rotations.
        float aspect = float(render->GetWidth()) / render->GetHeight();
        float halfAngle = atanf(tanf(.5f) / SDL_max(1.f, aspect));
        float extent = radius > 0.f ? radius : 1.f;
        float distance = 1.1f * extent * zoom / sinf(halfAngle);
        float horizontal = distance * cosf(pitch);
        VxVector eye = center + VxVector(horizontal * sinf(yaw), distance * sinf(pitch), -horizontal * cosf(yaw));
        cam->SetFov(1.f);
        cam->SetFrontPlane(SDL_max(.001f * extent, distance - extent * 1.1f));
        cam->SetBackPlane(distance + extent * 1.2f);
        cam->SetAspectRatio(render->GetWidth(), render->GetHeight());
        cam->SetPosition(&eye);
        cam->LookAt(&center);
    }

    bool CreateScene(const char *module, XString &filename) {
        if (*module) {
            library = SDL_LoadObject(module);
            if (!library) return false;
        }
        if (library && filename.Empty()) {
            auto entry = reinterpret_cast<NemoGetScene>(SDL_LoadFunction(library, "NemoGetSceneAPI"));
            const NemoScene *candidate = entry ? entry() : nullptr;
            if (!candidate || candidate->size < sizeof(NemoScene) ||
                candidate->version != NEMO_SCENE_VERSION || !candidate->create || !candidate->attach)
                return SDL_SetError("Unsupported application scene ABI");
            if (!candidate->create(context, &scene)) return SDL_SetError("Scene creation failed");
            api = candidate;
            auto get = reinterpret_cast<NemoGetCheckpoint>(SDL_LoadFunction(library, "NemoGetCheckpointAPI"));
            auto *provider = get ? get() : nullptr;
            if (provider && provider->size >= sizeof(NemoCheckpoint) &&
                provider->version == NEMO_CHECKPOINT_VERSION && provider->schema && provider->bytes &&
                provider->bytes <= 4 * 1024 * 1024 && provider->capture && provider->restore)
                checkpoint = provider;
            SDL_ClearError();
        } else if (!OpenFile(filename)) return false;
        if (!context->GetCurrentLevel()) {
            auto *level = static_cast<CKLevel *>(context->CreateObject(CKCID_LEVEL, (CKSTRING)"Level",
                                                                       CK_OBJECTCREATION_NONAMECHECK));
            if (!level) return false;
            context->SetCurrentLevel(level);
            if (preview) {
                MeasureModel();
                XObjectPointerArray objects = context->GetObjectListByType(CKCID_RENDEROBJECT, TRUE);
                for (int i = 0; i < objects.Size(); ++i)
                    level->GetLevelScene()->AddObjectToScene(static_cast<CKRenderObject *>(objects[i]), FALSE);
            }
        }
        return true;
    }

    bool Attach(int width, int height, const char *module, XString &filename, JNIEnv *env, jobjectArray paths) {
        const bool initial = !context;
        XString saves;
        if (initial) {
            if (CKCreateContext(&context, window, 0, 0) != CK_OK || !context)
                return SDL_SetError("CKCreateContext failed");
            CKPluginEntry *engine = CKGetPluginManager()->GetPluginInfo(
                CKPLUGIN_RENDERENGINE_DLL, context->GetSelectedRenderEngine());
            if (!engine || engine->m_PluginInfo.m_GUID != CKGUID(0xAABCF63, 0) ||
                engine->m_PluginInfo.m_Version < CK_RENDER_MANAGER_WINDOW_VERSION)
                return SDL_SetError("CK2_3D does not support window rebinding");
            context->SetVirtoolsVersion(CK_VIRTOOLS_DEV, 0x2000043);
            context->SetInterfaceMode(FALSE, Log, &diagnostics);
#ifdef NEMO_SDL_SOUND
            audio = static_cast<SdlSoundManager *>(context->GetManagerByName((CKSTRING)"SDL Sound Manager"));
            if (audio) audio->SetHostAudible(false);
#endif
            context->GetTimeManager()->ChangeLimitOptions(CK_FRAMERATE_FREE);
            const jsize count = env->GetArrayLength(paths);
            for (jsize i = 0; i < count; ++i) {
                jstring entry = (jstring)env->GetObjectArrayElement(paths, i);
                XString path;
                const bool valid = ReadJavaText(env, entry, path);
                env->DeleteLocalRef(entry);
                if (!valid || path.Empty()) return SDL_SetError("Invalid project path");
                if (i == 0) {
                    saves = path;
                    continue;
                }
                if (i == 1) context->GetPathManager()->SetProjectRoots(path.CStr(), saves.CStr());
                // The imported tree is the access boundary. Relative script paths
                // start beside the selected entry, including inside ZIP wrappers.
                if (i == 2 && !context->GetPathManager()->ChangeProjectDirectory(path.CStr()))
                    return SDL_SetError("Project entry directory unavailable");
                const int categories[] = {DATA_PATH_IDX, BITMAP_PATH_IDX, SOUND_PATH_IDX};
                for (int category : categories)
                    context->GetPathManager()->AddPath(category, path);
            }
            CKRenderManager *manager = context->GetRenderManager();
            CKRECT rect = {0, 0, width, height};
            for (int i = 0; manager && i < manager->GetRenderDriverCount(); ++i) {
                VxDriverDesc *driver = manager->GetRenderDriverDescription(i);
                if (driver && !SDL_strcmp(driver->DriverName, "sdlgpu")) {
                    SDL_ClearError();
                    render = manager->CreateRenderContext(window, i, &rect, FALSE, 32, -1, -1, 0);
                    if (!render) {
                        XString detail(SDL_GetError());
                        return SDL_SetError("SDL_GPU Vulkan %dx%d: %s", width, height,
                                            detail.Empty() ? "render context unavailable" : detail.CStr());
                    }
                    break;
                }
            }
            if (!render) return SDL_SetError("Missing SDL_GPU rasterizer");
            // Rebinding a window must preserve the running scene's precision.
            VxInitializeMathEnvironment();
            render->SetClearBackground(TRUE);
            render->SetClearZBuffer(TRUE);
        }
        CKInputManager *input = static_cast<CKInputManager *>(context->GetManagerByGuid(INPUT_MANAGER_GUID));
        if (!input || !input->SetInputViewport(window, VxRect(0, 0, float(width), float(height)), width, height))
            return SDL_SetError("Input viewport unavailable");
        if (!initial) input->Pause(FALSE);
        if (initial && !CreateScene(module, filename)) return false;
#ifdef NEMO_TT_INTERFACE
        if (initial && !api && !preview) {
            if (auto *tt = InterfaceManager::GetManager(context)) {
                XString registry;
                if (!saves.Empty() && VxMakePath(registry, saves.CStr(), "settings.ini"))
                    tt->SetRegistryFile(registry.CStr());
                if (!library && tt->GetRegistryFile()) tt->SetRegistryObserver(ObserveSetting, this);
                if (!tt->GetGameInfo()) {
                    auto *game = new CGameInfo(tt->GetDefaultRegistryPath());
                    SDL_strlcpy(game->path, ".", sizeof(game->path));
                    const char *base = SDL_strrchr(filename.CStr(), '/');
                    SDL_strlcpy(game->fileName, base ? base + 1 : filename.CStr(), sizeof(game->fileName));
                    tt->SetGameInfo(game);
                }
                tt->SetDriver(render->GetDriverIndex());
                tt->SetWindowActivated();
                tt->SetPlayerCommandHandler([](InterfaceManager *manager, const TTPlayerCommand &command, void *) {
                    if (command.type != TT_PLAYER_COMMAND_SCREEN_MODE_CHANGE) return 0;
                    // The Activity owns the actual display mode. Preserve the validated
                    // selection for scripts that query it again after this command.
                    if (command.param1 != manager->GetDriver()) return 0;
                    manager->SetScreenMode(command.param0);
                    return 1;
                }, nullptr);
            }
        }
#endif
        CKLevel *level = context->GetCurrentLevel();
        if (!level) return SDL_SetError("Level unavailable");
        if (initial) {
            level->AddRenderContext(render, TRUE);
            CKCamera *cam = nullptr;
            if (preview) {
                cam = static_cast<CKCamera *>(context->CreateObject(CKCID_CAMERA, (CKSTRING)"Preview"));
                if (!cam) return false;
            } else {
                const XObjectPointerArray &cams = context->GetObjectListByType(CKCID_CAMERA, TRUE);
                if (cams.Size()) cam = static_cast<CKCamera *>(cams[0]);
            }
            if (cam) render->AttachViewpointToCamera(cam);
        }
        if (preview) {
            CKCamera *cam = render->GetAttachedCamera();
            if (!cam) return SDL_SetError("Preview camera unavailable");
            PositionPreview(cam);
        }
        if (api && !api->attach(context, render, scene)) return SDL_SetError("Scene attachment failed");
        if (initial && library && !api) {
            auto entry = reinterpret_cast<NemoGetProject>(SDL_LoadFunction(library, "NemoGetProjectAPI"));
            auto *project = entry ? entry() : nullptr;
            if (!project || project->size < sizeof(NemoProject) || project->version != NEMO_PROJECT_VERSION ||
                !project->beforeLaunch || !project->beforeLaunch(level, filename.CStr()))
                return SDL_SetError("Application project setup failed");
        }
        attached = true;
        if (initial && !api && !preview && level->LaunchScene(nullptr) != CK_OK)
            return SDL_SetError("Scene launch failed");
        return true;
    }
};

// All views share the SDL thread, but each scene can change its precision.
Session *currentSession = nullptr;

Session *SelectSession(jlong handle) {
    Session *session = reinterpret_cast<Session *>(handle);
    if (currentSession != session) {
        if (currentSession) currentSession->controlWord = VxGetFPUControlWord();
        if (session) VxSetFPUControlWord(session->controlWord);
        currentSession = session;
    }
    return session;
}
}

#define NEMO(name) JNICALL Java_org_nemo2_android_NemoView_##name

extern "C" JNIEXPORT jstring NEMO(nativeError)(JNIEnv *env, jclass) {
    return JavaText(env, SDL_GetError());
}

extern "C" JNIEXPORT jlong NEMO(nativeOpen)(JNIEnv *, jclass) {
    SelectSession(0);
    VxInitializeMathEnvironment();
    if (!users && !Start()) {
        __android_log_print(ANDROID_LOG_ERROR, "NeMo2", "Startup: %s", SDL_GetError());
        return 0;
    }
    ++users;
    currentSession = new Session;
    return reinterpret_cast<jlong>(currentSession);
}

extern "C" JNIEXPORT jstring NEMO(nativeSetWindow)(JNIEnv *env, jclass, jlong handle, jobject surface,
        jint format, jint width, jint height) {
    Session *session = SelectSession(handle);
    ANativeWindow *native = ANativeWindow_fromSurface(env, surface);
    if (!native) return env->NewStringUTF("Surface unavailable");
    const bool ok = session->SetWindow(native, format, width, height);
    ANativeWindow_release(native);
    return ok ? nullptr : JavaText(env, SDL_GetError());
}

extern "C" JNIEXPORT jstring NEMO(nativeAttach)(JNIEnv *env, jclass, jlong handle, jint width, jint height,
        jstring module, jstring file, jobjectArray paths) {
    Session *session = SelectSession(handle);
    XString library, filename;
    if (!session->context) {
        if (!ReadJavaText(env, module, library)) return env->NewStringUTF("Invalid library name");
        if (!ReadJavaText(env, file, filename)) return env->NewStringUTF("Invalid entry filename");
    }
    if (!session->Attach(width, height, library.CStr(), filename, env, paths))
        return JavaText(env, SDL_GetError());
    CKRenderContext *render = session->render;
    CK3dEntity *root = render->GetViewpoint();
    CKMaterial *background = render->GetBackgroundMaterial();
    __android_log_print(ANDROID_LOG_DEBUG, "NeMo2", "Bound session %u to window %u render=%u root=%u background=%u",
                        session->serial, SDL_GetWindowID(session->window), render->GetID(),
                        CKOBJID(root), CKOBJID(background));
    return nullptr;
}

extern "C" JNIEXPORT void NEMO(nativeDetach)(JNIEnv *, jclass, jlong handle) {
    if (!SelectSession(handle)->Detach())
        __android_log_print(ANDROID_LOG_WARN, "NeMo2", "%s", SDL_GetError());
}

extern "C" JNIEXPORT void NEMO(nativeClose)(JNIEnv *, jclass, jlong handle) {
    delete SelectSession(handle);
    currentSession = nullptr;
}

extern "C" JNIEXPORT void NEMO(nativePause)(JNIEnv *, jclass, jlong handle) {
    SelectSession(handle)->Pause();
}

extern "C" JNIEXPORT jboolean NEMO(nativeWantsAudio)(JNIEnv *, jclass, jlong handle) {
#ifdef NEMO_SDL_SOUND
    SdlSoundManager *audio = SelectSession(handle)->audio;
    return audio && audio->WantsOutput();
#else
    return false;
#endif
}

extern "C" JNIEXPORT void NEMO(nativeSetAudible)(JNIEnv *, jclass, jlong handle, jboolean audible) {
#ifdef NEMO_SDL_SOUND
    if (SdlSoundManager *audio = SelectSession(handle)->audio) audio->SetHostAudible(audible);
#endif
}

// A paused view can get a new Surface without taking a simulation step.
extern "C" JNIEXPORT jint NEMO(nativeRedraw)(JNIEnv *, jclass, jlong handle) {
    Session &session = *SelectSession(handle);
    if (!session.attached || !session.render) return CKERR_INVALIDOPERATION;
    return session.Render();
}

extern "C" JNIEXPORT jbyteArray NEMO(nativeCapture)(JNIEnv *env, jclass, jlong handle) {
    Session &s = *SelectSession(handle);
    const auto *provider = s.checkpoint;
    if (!provider || !s.attached || s.context->GetDebugContext()->InDebug) return nullptr;
    XArray<CKBYTE> payload;
    payload.Resize(provider->bytes);
    if (!provider->capture(s.context, s.scene, payload.Begin())) return nullptr;
    jbyteArray result = env->NewByteArray(4 + provider->bytes);
    if (!result) return nullptr;
    env->SetByteArrayRegion(result, 0, 4, reinterpret_cast<const jbyte *>(&provider->schema));
    env->SetByteArrayRegion(result, 4, provider->bytes, reinterpret_cast<const jbyte *>(payload.Begin()));
    return result;
}

extern "C" JNIEXPORT jboolean NEMO(nativeRestore)(JNIEnv *env, jclass, jlong handle, jbyteArray data) {
    Session &s = *SelectSession(handle);
    const auto *provider = s.checkpoint;
    if (!provider || !s.attached || s.active || env->GetArrayLength(data) != 4 + provider->bytes) return false;
    uint32_t schema;
    env->GetByteArrayRegion(data, 0, 4, reinterpret_cast<jbyte *>(&schema));
    if (schema != provider->schema) return false;
    XArray<CKBYTE> payload;
    payload.Resize(provider->bytes);
    env->GetByteArrayRegion(data, 4, provider->bytes, reinterpret_cast<jbyte *>(payload.Begin()));
    return provider->restore(s.context, s.scene, payload.Begin());
}

extern "C" JNIEXPORT jstring NEMO(nativeNextProject)(JNIEnv *env, jclass, jlong handle) {
    return JavaText(env, SelectSession(handle)->nextProject.CStr());
}

extern "C" JNIEXPORT void NEMO(nativeSelectSession)(JNIEnv *, jclass, jlong handle) {
    SelectSession(handle);
}

extern "C" JNIEXPORT jint NEMO(nativeFrame)(JNIEnv *, jclass, jlong handle) {
    Session &s = *SelectSession(handle);
    if (!s.attached) return CKERR_INVALIDOPERATION;
    SDL_Event event;
    while (SDL_PollEvent(&event)) {} // CK managers have their own window-filtered watches.
    if (!s.Play()) return CKERR_NOCURRENTLEVEL;
    Uint64 now = SDL_GetTicksNS();
    float seconds = s.lastTick ? float(now - s.lastTick) * 1.e-9f : 0;
    s.lastTick = now;
    if (s.api && s.api->frame) s.api->frame(s.context, s.render, s.scene, SDL_min(seconds, .1f));
    if (s.preview) {
        if (auto *cam = s.render->GetAttachedCamera()) s.PositionPreview(cam);
    }
    if (!s.preview) {
        s.PollPointer();
        s.context->GetTimeManager()->ResetChronos(TRUE, TRUE);
        int error = s.Process();
        if (error != CK_OK) {
            if (error < 0) __android_log_print(ANDROID_LOG_ERROR, "NeMo2", "Process failed %d", error);
            return error;
        }
        if (!s.library) s.diagnostics.Frame(s.context);
        auto *camera = s.render->GetAttachedCamera();
        if (camera && camera->GetID() != s.lastCamera) {
            s.lastCamera = camera->GetID();
            __android_log_print(ANDROID_LOG_DEBUG, "NeMo2.CK", "window %u camera %s",
                                SDL_GetWindowID(s.window), camera->GetName() ? camera->GetName() : "-");
        }
#ifdef NEMO_TT_INTERFACE
        if (auto *tt = InterfaceManager::GetManager(s.context)) {
            TTPlayerCommand command;
            while (tt->PollPlayerCommand(command)) {
                if (command.type == TT_PLAYER_COMMAND_EXIT_TO_SYSTEM ||
                    command.type == TT_PLAYER_COMMAND_EXIT_TO_TITLE) return 1;
                if (command.type == TT_PLAYER_COMMAND_CMO_RESTART) {
                    s.nextProject = "";
                    return 3;
                }
                if (command.type == TT_PLAYER_COMMAND_CMO_LOAD) {
                    s.nextProject = command.text;
                    if (s.context->GetPathManager()->ResolveFileName(s.nextProject, DATA_PATH_IDX) == CK_OK)
                        return 3;
                    s.context->OutputToConsoleEx((CKSTRING)"LoadCMO failed: %s", command.text.CStr());
                } else {
                    s.context->OutputToConsoleEx((CKSTRING)"Unsupported player command %d", command.type);
                }
            }
        }
#endif
    }
    int result = s.Render();
    if (result < CK_OK) {
        XString trace;
        s.diagnostics.Report(s.context, trace);
        __android_log_print(ANDROID_LOG_ERROR, "NeMo2", "Render failed %d\n%s", result, trace.CStr());
    }
    return result;
}

extern "C" JNIEXPORT void NEMO(nativeTouch)(JNIEnv *, jclass, jlong handle, jint action, jint pointer, jfloat x, jfloat y) {
    Session &s = *SelectSession(handle);
    if (!s.attached) return;
    if (action == 3) return s.Cancel();
    if (!s.Play()) return;
    if (s.api && s.api->touch) {
        s.api->touch(s.scene, action, pointer, x, y);
        return;
    }
    if (action == 0 && s.mouse < 0) s.mouse = pointer;
    if (pointer != s.mouse) return;
    if (s.preview) {
        if (action == 2) {
            s.yaw += (x - s.lastX) * .008f;
            s.pitch = SDL_clamp(s.pitch + (y - s.lastY) * .006f, -1.5f, 1.5f);
        }
        s.lastX = x;
        s.lastY = y;
        if (action == 1) s.mouse = -1;
        return;
    }
    SDL_Event event{};
    event.type = SDL_EVENT_MOUSE_MOTION;
    event.motion.windowID = SDL_GetWindowID(s.window);
    event.motion.x = x;
    event.motion.y = y;
    event.motion.xrel = x - s.lastX;
    event.motion.yrel = y - s.lastY;
    SDL_PushEvent(&event);
    s.lastX = x;
    s.lastY = y;
    if (action == 0) {
        s.hoverFrames = 2;
        s.pendingRelease = false;
    }
    if (action == 1) s.pendingRelease = true;
}

extern "C" JNIEXPORT void NEMO(nativeZoom)(JNIEnv *, jclass, jlong handle, jfloat scale) {
    Session &s = *SelectSession(handle);
    if (s.preview && scale > 0) s.zoom = SDL_clamp(s.zoom / scale, .02f, 50.f);
}

extern "C" JNIEXPORT jint NEMO(nativeContent)(JNIEnv *, jclass, jlong handle) {
    Session &s = *SelectSession(handle);
    return !s.preview ? 0 : s.radius > 0.f ? 1 : 2;
}

extern "C" JNIEXPORT jobjectArray NEMO(nativeSettings)(JNIEnv *env, jclass, jlong handle) {
#ifdef NEMO_TT_INTERFACE
    Session &session = *SelectSession(handle);
    const char *path = session.SettingsFile();
    if (!path || session.settings.Size() == 0) return nullptr;
    auto values = env->NewObjectArray(session.settings.Size() * 4, env->FindClass("java/lang/String"), nullptr);
    if (!values) return nullptr;
    VxConfig config(VXCONFIG_ROOT_LOCAL_MACHINE, "", path);
    for (int i = 0; i < session.settings.Size(); ++i) {
        const auto &item = session.settings[i];
        char value[256]{};
        config.OpenSection(item.section.CStr(), VxConfig::READ);
        bool found = !item.missing && config.ReadStringEntry(item.key.CStr(), value, sizeof(value));
        const char *fields[] = {item.section.CStr(), item.key.CStr(), item.Kind(), found ? value : nullptr};
        for (int j = 0; j < 4; ++j) SetJavaText(env, values, i * 4 + j, fields[j]);
    }
    return values;
#else
    return nullptr;
#endif
}

// The UI can only address a scalar previously requested by this context.
extern "C" JNIEXPORT jboolean NEMO(nativeWriteSetting)(JNIEnv *env, jclass, jlong handle, jint index, jstring input) {
#ifdef NEMO_TT_INTERFACE
    Session &session = *SelectSession(handle);
    const char *path = session.SettingsFile();
    if (!path || index < 0 || index >= session.settings.Size()) return false;
    auto &item = session.settings[index];
    VxConfig config(VXCONFIG_ROOT_LOCAL_MACHINE, "", path);
    XString text;
    if (!ReadJavaText(env, input, text) || text.Length() > 255) return false;
    const char *value = text.CStr();
    const char *key = item.key.CStr();
    const char *section = item.section.CStr();
    char *end = nullptr;
    bool saved = false;
    if (item.type == CKPGUID_STRING) {
        config.OpenSection(section, VxConfig::WRITE);
        config.WriteStringEntry(key, value);
        config.OpenSection(section, VxConfig::READ);
        char read[256]{};
        saved = config.ReadStringEntry(key, read, sizeof(read)) && !SDL_strcmp(value, read);
    } else if (item.type == CKPGUID_FLOAT) {
        float number = strtof(value, &end), read;
        if (end == value || *end || !isfinite(number)) return false;
        config.OpenSection(section, VxConfig::WRITE);
        config.WriteFloatEntry(key, number);
        config.OpenSection(section, VxConfig::READ);
        saved = config.ReadFloatEntry(key, &read) && read == number;
    } else {
        long number = strtol(value, &end, 10);
        if (end == value || *end || number < INT_MIN || number > INT_MAX ||
            (item.type == CKPGUID_BOOL && number != 0 && number != 1)) return false;
        config.OpenSection(section, VxConfig::WRITE);
        config.WriteIntegerEntry(key, int(number));
        config.OpenSection(section, VxConfig::READ);
        int read;
        saved = config.ReadIntegerEntry(key, &read) && read == number;
    }
    if (saved) item.missing = false;
    return saved;
#else
    return false;
#endif
}

extern "C" JNIEXPORT jstring NEMO(nativePlugins)(JNIEnv *env, jclass) {
    auto *manager = CKGetPluginManager();
    XString report;
    report << manager->GetPluginDllCount() << " modules    " << CKGetPrototypeDeclarationCount() << " behaviors\n";
    for (int c = 0; c < manager->GetCategoryCount(); ++c) {
        if (!manager->GetPluginCount(c)) continue;
        report << "\n" << manager->GetCategoryName(c) << "\n";
        for (int i = 0; i < manager->GetPluginCount(c); ++i) {
            auto *entry = manager->GetPluginInfo(c, i);
            auto *dll = manager->GetPluginDllInfo(entry->m_PluginDllIndex);
            const auto &info = entry->m_PluginInfo;
            char line[128];
            SDL_snprintf(line, sizeof(line), " [%d]  %08x:%08x  v%08x", entry->m_PositionInDll,
                         unsigned(info.m_GUID.d1), unsigned(info.m_GUID.d2), unsigned(info.m_Version));
            report << dll->m_DllFileName << line << (dll->m_Static ? "  built-in" : "") << "\n";
            if (report.Length() > 28000) return JavaText(env, report.CStr());
        }
    }
    return JavaText(env, report.CStr());
}

extern "C" JNIEXPORT jstring NEMO(nativeDiagnostics)(JNIEnv *env, jclass, jlong handle) {
    Session &s = *SelectSession(handle);
    XString report;
    s.diagnostics.Report(s.context, report);
    return JavaText(env, report.CStr());
}

extern "C" JNIEXPORT jstring NEMO(nativeInspect)(JNIEnv *env, jclass, jlong handle) {
    Session &s = *SelectSession(handle);
    auto *ctx = s.context;
    XString report;
    report << (s.preview ? "Model" : "Scene") << "    " << ctx->GetObjectCount() << " objects\n";
    VxStats render{};
    s.render->GetStats(&render);
    report << "Vulkan  " << s.render->GetWidth() << " × " << s.render->GetHeight()
           << "    " << render.NbTrianglesDrawn << " triangles    " << render.NbLinesDrawn << " lines\n";
    if (!s.preview) {
        CKStats stats{};
        ctx->GetProfileStats(&stats);
        report << "CK " << stats.ProcessTime << " ms    " << stats.BehaviorsExecuted
               << " behaviors    " << stats.BehaviorDelayedLinks << " delayed links\n";
    }
    auto *debug = ctx->GetDebugContext();
    if (s.breakpoint) report << "Breakpoint #" << int(s.breakpoint) << "   " << s.hits << "/" << s.stopAt << "\n";
    if (debug->InDebug && debug->CurrentBehavior) {
        CKBehavior *node = debug->CurrentBehavior;
        report << "▶ #" << int(node->GetID()) << " " << (node->GetName() ? node->GetName() : "-") << "\n";
        for (int i = 0; i < node->GetLocalParameterCount() && i < 64; ++i) {
            CKParameterLocal *p = node->GetLocalParameter(i);
            if (!p) continue;
            report << "  " << (p->GetName() ? p->GetName() : "?") << " = ";
            // Never invoke parameter operations or script callbacks during inspection.
            auto *data = p->GetReadDataPtr(FALSE);
            if (data && p->GetDataSize() == 4 && (p->GetGUID() == CKPGUID_INT || p->GetGUID() == CKPGUID_BOOL)) {
                int value;
                SDL_memcpy(&value, data, sizeof(value));
                report << value;
            } else if (data && p->GetDataSize() == 4 && p->GetGUID() == CKPGUID_FLOAT) {
                float value;
                SDL_memcpy(&value, data, sizeof(value));
                report << value;
            } else report << "[" << p->GetDataSize() << " bytes]";
            report << "\n";
        }
        for (int i = 0; node && i < 32; ++i) {
            report << "  ↳ #" << int(node->GetID()) << " " << (node->GetName() ? node->GetName() : "-") << "\n";
            node = node->GetParent();
        }
    }
    const CK_CLASSID types[] = {CKCID_LEVEL, CKCID_SCENE, CKCID_CAMERA, CKCID_3DENTITY,
                                CKCID_2DENTITY, CKCID_BEHAVIOR, CKCID_DATAARRAY};
    for (auto type : types) {
        const auto &objects = ctx->GetObjectListByType(type, TRUE);
        if (!objects.Size()) continue;
        report << "\n" << CKClassIDToString(type) << " (" << objects.Size() << ")\n";
        for (int i = 0; i < objects.Size() && i < 128; ++i) {
            auto *obj = objects[i];
            report << "  #" << int(obj->GetID()) << "  " << (obj->GetName() ? obj->GetName() : "-") << "\n";
            if (report.Length() > 24000) break;
        }
    }
    return JavaText(env, report.CStr());
}

// Return labels and their object IDs together, from the same scheduler boundary.
// The first three integers describe the selected node, parent and total row count.
extern "C" JNIEXPORT jobjectArray NEMO(nativeGraph)(JNIEnv *env, jclass, jlong handle, jint id,
                                                     jint offset, jintArray navigation) {
    Session &s = *SelectSession(handle);
    if (s.preview || s.api || offset < 0 || env->GetArrayLength(navigation) != 35) return nullptr;
    auto *ctx = s.context;
    auto *debug = ctx->GetDebugContext();
    if (id < 0) id = debug->InDebug && debug->CurrentBehavior ? debug->CurrentBehavior->GetID() : 0;
    auto *node = id ? CKBehavior::Cast(ctx->GetObject(id)) : nullptr;
    if (id && !node) return nullptr;
    CKBehavior *roots[32]{};
    int children = 0;
    if (node) children = node->GetSubBehaviorCount();
    else {
        int count = ctx->GetObjectsCountByClassID(CKCID_BEHAVIOR);
        auto *ids = ctx->GetObjectsListByClassID(CKCID_BEHAVIOR);
        for (int i = 0; i < count; ++i) {
            auto *root = static_cast<CKBehavior *>(ctx->GetObject(ids[i]));
            if (!root || root->GetParent()) continue;
            if (children >= offset && children - offset < 32) roots[children - offset] = root;
            ++children;
        }
    }
    int total = children + (node ? node->GetSubBehaviorLinkCount() : 0);
    int rows = SDL_clamp(total - offset, 0, 32);
    jint nav[35] = {id, node && node->GetParent() ? int(node->GetParent()->GetID()) : 0, total};
    auto labels = env->NewObjectArray(rows + 1, env->FindClass("java/lang/String"), nullptr);
    if (!labels) return nullptr;
    XString title;
    if (node) title << "#" << id << "  " << (node->GetName() ? node->GetName() : "-");
    else title << "Scripts";
    SetJavaText(env, labels, 0, title.CStr());
    for (int row = 0; row < rows; ++row) {
        int index = offset + row;
        XString line;
        if (index < children) {
            auto *child = node ? node->GetSubBehavior(index) : roots[row];
            if (child) {
                nav[3 + row] = child->GetID();
                line << (child->IsActive() ? "●  " : "○  ") << "#" << int(child->GetID())
                     << "  " << (child->GetName() ? child->GetName() : "-");
            }
        } else {
            auto *link = node->GetSubBehaviorLink(index - children);
            auto *from = link ? link->GetInBehaviorIO() : nullptr;
            auto *to = link ? link->GetOutBehaviorIO() : nullptr;
            if (from && to && from->GetOwner() && to->GetOwner()) {
                nav[3 + row] = to->GetOwner()->GetID();
                line << "#" << int(from->GetOwner()->GetID()) << "." << (from->GetName() ? from->GetName() : "-")
                     << " → #" << int(to->GetOwner()->GetID()) << "." << (to->GetName() ? to->GetName() : "-")
                     << "    Δ " << link->GetActivationDelay() << "/" << link->GetInitialActivationDelay();
            }
        }
        SetJavaText(env, labels, row + 1, line.Empty() ? "-" : line.CStr());
    }
    env->SetIntArrayRegion(navigation, 0, 35, nav);
    return labels;
}

extern "C" JNIEXPORT jboolean NEMO(nativeDebug)(JNIEnv *, jclass, jlong handle, jint mode, jint id, jint count) {
    Session &s = *SelectSession(handle);
    if (s.preview || s.api) return false;
    if (mode == 0) {
        if (id && !CKBehavior::Cast(s.context->GetObject(id))) return false;
        s.breakpoint = id;
        s.stopAt = SDL_max(1, count);
        s.hits = 0;
    }
    s.step = mode;
    return true;
}

extern "C" JNIEXPORT void NEMO(nativeCommitText)(JNIEnv *env, jclass, jlong handle, jstring text) {
    Session &s = *SelectSession(handle);
    if (!s.attached || s.preview || !s.Play()) return;
    XString value;
    if (!ReadJavaText(env, text, value)) return;
    auto *messages = s.context->GetMessageManager();
    auto type = messages->AddMessageType((CKSTRING)"OnTextInput");
    auto *parameter = s.context->CreateCKParameterLocal(nullptr, CKPGUID_STRING, TRUE);
    if (!parameter) return;
    if (parameter->SetValue(value.CStr(), value.Length() + 1) == CK_OK) {
        auto *message = messages->SendMessageBroadcast(type);
        if (message && message->AddParameter(parameter, TRUE) == CK_OK) return;
    }
    CKDestroyObject(parameter, CK_DESTROY_TEMPOBJECT);
}

extern "C" JNIEXPORT void NEMO(nativeKey)(JNIEnv *, jclass, jlong handle, jint scancode, jboolean down) {
    Session &s = *SelectSession(handle);
    // OnCKPlay clears queued input. Start the frame's session before posting its first key.
    if (!s.attached || scancode <= 0 || scancode >= SDL_SCANCODE_COUNT || !s.Play()) return;
    SDL_Event event{};
    event.type = down ? SDL_EVENT_KEY_DOWN : SDL_EVENT_KEY_UP;
    event.key.windowID = SDL_GetWindowID(s.window);
    event.key.down = down;
    event.key.scancode = static_cast<SDL_Scancode>(scancode);
    event.key.key = SDL_GetKeyFromScancode(event.key.scancode, SDL_KMOD_NONE, true);
    SDL_PushEvent(&event);
}
