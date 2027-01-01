"""Prepare a private, pinned SDL tree. Never patch the caller's SDL checkout."""
import argparse
import hashlib
import os
from pathlib import Path
import tarfile
import tempfile
import urllib.request

VERSION = "3.4.22"
DIGEST = "60311d7eb782ba4db8dcf29c01c25e04071973a464a31dd96016dcdbe3ec9427"
URL = f"https://github.com/libsdl-org/SDL/releases/download/release-{VERSION}/SDL3-{VERSION}.tar.gz"


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError(f"SDL {VERSION} patch mismatch at {before!r}")
    return source.replace(before, after)


def patch_window(source):
    # Android_Window remains the exclusive SDLActivity-owned window.
    # An embedded view owns its Surface and forwards events directly to the host.
    source = replace_once(source, "    bool result = true;", """    bool result = true;

    // NeMo2 Android: wrap the caller's Vulkan Surface, independently of SDLActivity.
    ANativeWindow *native = SDL_GetPointerProperty(create_props, "NeMo2.ANativeWindow", NULL);
    if (native) {
        if (!(window->flags & SDL_WINDOW_VULKAN) || (window->flags & SDL_WINDOW_OPENGL)) {
            return SDL_SetError("Embedded Android windows require Vulkan");
        }
        data = SDL_calloc(1, sizeof(*data));
        if (!data) {
            return false;
        }
        ANativeWindow_acquire(native);
        data->native_window = native;
        window->internal = data;
        SDL_SetPointerProperty(SDL_GetWindowProperties(window), SDL_PROP_WINDOW_ANDROID_WINDOW_POINTER, native);
        return true;
    }""")
    # Only the Activity window owns Android_Window. Keep SDL's native window
    # cleanup inside the mutex for both Activity and embedded windows.
    return replace_once(source, """    if (window == Android_Window) {
        Android_Window = NULL;""", """    {
        if (window == Android_Window) {
            Android_Window = NULL;
        }""")


def patch_video(source):
    # SurfaceHolder reports the new size of one embedded window. SDL's
    # Android_SendResize uses the global SDLActivity window dimensions.
    create = "static SDL_VideoDevice *Android_CreateDevice(void)"
    source = replace_once(source, create, """static void Android_SetWindowSize(SDL_VideoDevice *_this, SDL_Window *window)
{
    if (window != Android_Window) {
        SDL_SendWindowEvent(window, SDL_EVENT_WINDOW_RESIZED, window->pending.w, window->pending.h);
    }
}

""" + create)
    title = "    device->SetWindowTitle = Android_SetWindowTitle;"
    return replace_once(source, title, title + "\n    device->SetWindowSize = Android_SetWindowSize;")


def patch_acquire(source):
    # SDL_AcquireGPUSwapchainTexture checks the in-flight fence without
    # waiting, but upstream still passes infinite timeout to the WSI.
    source = replace_once(source, """            SDL_MAX_UINT64,
            windowData->imageAvailableSemaphore""", """            // NeMo2 Android: a busy view must yield to other surfaces.
            block ? SDL_MAX_UINT64 : 0,
            windowData->imageAvailableSemaphore""")
    success = "        if (acquireResult == VK_SUCCESS || acquireResult == VK_SUBOPTIMAL_KHR) {"
    return replace_once(source, success, """        if (acquireResult == VK_NOT_READY || acquireResult == VK_TIMEOUT) {
            return true;  // caller receives no texture, as for an unsignaled fence
        }
""" + success)


def patch_vulkan(source):
    source = patch_acquire(source)
    # Keep only the driver's serialized data across Surface changes. The device
    # and its pipelines still belong to one render context.
    source = replace_once(source, '#include "../SDL_sysgpu.h"',
                          '#include "../SDL_sysgpu.h"\n#include "../../SDL_properties_c.h"')
    source = replace_once(source, "    VkDevice logicalDevice;", """    VkDevice logicalDevice;
    VkPipelineCache pipelineCache;""")
    claim = "            SDL_SetPointerProperty(SDL_GetWindowProperties(window), WINDOW_PROPERTY_DATA, windowData);"
    source = replace_once(source, claim, claim + """
            SDL_PropertiesID cache = (SDL_PropertiesID)SDL_GetNumberProperty(SDL_GetWindowProperties(window), "NeMo2.GPUCache", 0);
            if (cache && !renderer->pipelineCache) {
                const size_t *data = SDL_GetPointerProperty(cache, "Vulkan", NULL);
                VkPipelineCacheCreateInfo info = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
                if (data) {
                    info.initialDataSize = *data;
                    info.pInitialData = data + 1;
                }
                if (renderer->vkCreatePipelineCache(renderer->logicalDevice, &info, NULL, &renderer->pipelineCache) != VK_SUCCESS) {
                    renderer->pipelineCache = VK_NULL_HANDLE;
                }
                SDL_ClearProperty(cache, "Vulkan");
            }""")
    source = replace_once(source, """    // TODO: enable pipeline caching
    vulkanResult = renderer->vkCreateGraphicsPipelines(
        renderer->logicalDevice,
        VK_NULL_HANDLE,""", """    vulkanResult = renderer->vkCreateGraphicsPipelines(
        renderer->logicalDevice,
        renderer->pipelineCache,""")
    release = "    SDL_ClearProperty(SDL_GetWindowProperties(window), WINDOW_PROPERTY_DATA);"
    source = replace_once(source, release, """    SDL_PropertiesID cache = (SDL_PropertiesID)SDL_GetNumberProperty(SDL_GetWindowProperties(window), "NeMo2.GPUCache", 0);
    if (cache && renderer->pipelineCache) {
        size_t size = 0;
        if (renderer->vkGetPipelineCacheData(renderer->logicalDevice, renderer->pipelineCache, &size, NULL) == VK_SUCCESS &&
            size && size <= 8 * 1024 * 1024) {
            size_t *data = SDL_malloc(sizeof(*data) + size);
            if (data && renderer->vkGetPipelineCacheData(renderer->logicalDevice, renderer->pipelineCache, &size, data + 1) == VK_SUCCESS) {
                *data = size;
                SDL_SetFreeableProperty(cache, "Vulkan", data);
            } else {
                SDL_free(data);
            }
        }
    }
""" + release)
    destroy = "    renderer->vkDestroyDevice(renderer->logicalDevice, NULL);"
    return replace_once(source, destroy, """    if (renderer->pipelineCache) {
        renderer->vkDestroyPipelineCache(renderer->logicalDevice, renderer->pipelineCache, NULL);
    }
""" + destroy)


def prepare(output, archive):
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"SDL3-{VERSION}"
    stamp = target / ".nemo-patch"
    revision = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if stamp.is_file() and stamp.read_text() == revision:
        return target
    if target.exists():
        raise RuntimeError(f"Use a fresh SDL output directory, already populated: {target}")
    if archive is None:
        archive = output / f"SDL3-{VERSION}.tar.gz"
        if not archive.exists():
            temp = archive.with_suffix(".part")
            urllib.request.urlretrieve(URL, temp)
            if hashlib.sha256(temp.read_bytes()).hexdigest() != DIGEST:
                raise RuntimeError("Unexpected SDL source archive")
            os.replace(temp, archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise RuntimeError("Wrong SDL source archive checksum")
    with tempfile.TemporaryDirectory(dir=output) as staging:
        with tarfile.open(archive) as package:
            # Only extract the exact digest above, including on older Python.
            package.extractall(staging, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        root = Path(staging) / target.name
        for name, patch in (("video/android/SDL_androidwindow.c", patch_window),
                            ("video/android/SDL_androidvideo.c", patch_video),
                            ("gpu/vulkan/SDL_gpu_vulkan.c", patch_vulkan)):
            file = root / "src" / name
            file.write_bytes(patch(file.read_text(encoding="utf-8")).encode("utf-8"))
        (root / stamp.name).write_text(revision)
        root.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path)
    options = parser.parse_args()
    print(prepare(options.output, options.archive))
