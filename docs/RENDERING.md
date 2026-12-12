# NeMo2 rendering

NeMo2 keeps Virtools rendering behavior while implementing it directly on modern graphics APIs.

## Language

Name code and tests after the engine operation, resource or data being handled.
For example, use message delivery, bitmap decoding, behavior prototypes, texture
stages, vertex streams and animation clock prediction. Test filenames, fixtures,
build targets and assertions should use the same terms. Describe floating-point
precision, rounding and storage explicitly. Use test names that identify the
inputs and expected result; omit labels that describe a development phase.

**Virtools-Style Rasterizer Interface**:
The private C++ surface built around `CKRasterizer`, `CKRasterizerDriver`, and `CKRasterizerContext`. It keeps the original class model and state/resource/draw vocabulary, but may improve method shapes when correctness or performance benefits.
_Avoid_: exact legacy clone, public SDK promise

The three classes are implementation-bearing bases, not pure interface-only classes. Rasterizer/driver ownership, enumeration, descriptions, and ordinary Context bookkeeping stay in their base implementation so concrete rasterizers only repeat behavior that genuinely differs.

**Concrete Rasterizer Context**:
Each concrete `CKRasterizerContext` implements SDL_GPU or OpenGL. It owns lifecycle, resources, native handles, transfers, presentation, and native command submission. It contains the fixed-function implementation directly; it does not sit behind a second graphics interface.
_Avoid_: backend adapter, provider, translation wrapper

**CKFFPLib component**:
Reusable fixed-function implementation used by the Concrete Rasterizer Context. It owns canonical render state, Virtools state interaction rules, draw validation, shader keys and constants, and CPU vertex/index conversion. It returns resolved fixed-function draw data but never owns a GPU device, creates native objects, submits commands, or implements `CKRasterizerContext`.
_Avoid_: backend-independent rasterizer, second rasterizer interface, context façade

**Rasterizer Handle**:
The opaque caller-visible `CKDWORD` identity returned by typed resource creation. Zero is invalid, and callers must stop using a handle after successful deletion. The Concrete Rasterizer Context validates kind and liveness before resolving its own native resource; allocation and reuse policy are implementation details.
_Avoid_: legacy object index, raw native handle, native resource id

**Original Feature Baseline**:
The observable behavior represented by the original `CKRasterizer` methods, object types, state operations, and capability reporting. An entry is complete only when the Concrete Rasterizer Context implements it, `CKFFPLib` supplies the shared fixed-function behavior, or capabilities explicitly report it unsupported. Silent no-ops are not complete.
_Avoid_: legacy feature list, best-effort compatibility

## Implementation direction

```text
CKSdlGpuRasterizerContext ── CKFFPLib state and draw resolution ── SDL_GPU
CKGLRasterizerContext     ── CKFFPLib state and draw resolution ── OpenGL 3.3 Core
```

There is no production `CKBackend*` interface between a context and its graphics API. Shared code is ordinary state/conversion/cache code with explicit inputs and outputs. Native resource creation, command encoding, synchronization, and presentation stay in the concrete context so hot calls are direct and backend-specific facilities remain usable.

OpenGL contexts resolve functions and own GL object names, sampler state,
uniform buffers, readback fences and program caches independently. The GL
implementation uses the common homogeneous depth and render-target origin
conventions. It renders the window through a texture, flipping once when
copying to the default framebuffer. Readbacks and texture copies use the same
top row as the engine. A borrowed context restores host state after a scene
or standalone operation. An external back buffer leaves presentation to the host.

The OpenGL driver probes color and depth/stencil renderbuffers together.
An MSAA count is usable only when both formats allocate that exact count.
A resize prepares replacement surfaces before releasing the current ones.
Moving the window alone keeps its external back buffer. Resizing detaches it
without destroying the imported texture.

Each context caches its vertex layouts and buffer bindings per VAO. Releasing
a buffer invalidates every VAO that refers to it. A failed submission fence
makes the device unavailable until the host shuts it down and recreates it.
Pending readbacks receive one cancellation during shutdown.

When the driver supports program binaries, the cache key covers the device,
driver, shader sources and shader ABI. The loader checks the header version,
key, format, length and checksum before submitting a binary. Both paths
validate active attribute locations and uniform blocks. A rejected binary
falls back to the embedded GLSL source.

For targeted checks, run `opengl_program_cache_tests` for the cache format,
`opengl_buffers_pixel_tests` for buffer updates and topology changes, and
`opengl_interop_pixel_tests` for borrowed contexts, external textures,
resizing and device recovery. Run GPU tests serially.

## Example dialogue

> Developer: Should fixed-function state be implemented in the SDL_GPU context itself?
>
> Rendering maintainer: No. The context contains the CKFFPLib component and consumes its resolved draw result.
>
> Developer: Should we add a generic device interface so CKFFPLib can submit the result?
>
> Rendering maintainer: No. The concrete context resolves its native program, layout, resources, and submits directly.
