# NeMo2

NeMo2 is a C++ reimplementation of the Virtools runtime. It includes the behavior
engine, math library, SDL_GPU and OpenGL rasterizers, input and sound managers, file readers,
and building blocks.

See the [C++ conventions](docs/CPP_STYLE.md) for runtime code and public headers.

## Build

Requirements: CMake 3.25+, SDL3 3.4.22+, Python 3.9+, and a C/C++ toolchain. Linux and macOS
presets use Ninja; Windows presets use Visual Studio.

```bash
git clone --recurse-submodules https://github.com/doyaGu/NeMo2.git
cd NeMo2
cmake --preset linux-x64-runtime
cmake --build --preset linux-x64-runtime-release
```

Choose the preset for your platform and architecture: `windows-x86`,
`windows-x64`, `windows-arm64`, `linux-x64`, `linux-arm64`, `macos-x64`, or
`macos-arm64`, followed by `-runtime` or `-static`. Set `CMAKE_PREFIX_PATH` when
SDL3 is outside the default package search path.

After updating the repository, initialize its nested dependencies:

```bash
git submodule update --init --recursive
```

See [BUILD.md](BUILD.md) for the complete preset matrix, dependency setup,
staging, and incremental builds.

## Modules

| Path | Repository | Purpose |
|------|------------|---------|
| `Source/VxMath` | [VxMath](https://github.com/doyaGu/VxMath) | Math, platform utilities, configuration, fonts |
| `Source/CK2` | [CK2](https://github.com/doyaGu/CK2) | Behavior engine and serialization |
| `Source/RenderEngine` | [CKRenderEngine](https://github.com/doyaGu/CKRenderEngine) | Rendering, SDL_GPU and OpenGL rasterizers |
| `Source/Managers/ParameterOperations` | [CKParameterOperations](https://github.com/doyaGu/CKParameterOperations) | Parameter operations |
| `Source/Managers/SdlInputManager` | [SdlInputManager](https://github.com/doyaGu/SdlInputManager) | Input |
| `Source/Managers/SdlSoundManager` | [SdlSoundManager](https://github.com/doyaGu/SdlSoundManager) | Sound |
| `Source/Plugins` | [CKPlugins](https://github.com/doyaGu/CKPlugins) | File readers |
| `Source/BuildingBlocks` | [CKBuildingBlocks](https://github.com/doyaGu/CKBuildingBlocks) | Behaviors, TT modules, physics |
| `Source/BuildingBlocks/Physics` | [CKPhysics](https://github.com/doyaGu/CKPhysics) | Official Physics module and its IVP dependency |

## Application integration

Select a module combination with `NEMO_MODULES`, using target names separated
by semicolons. `NONE` keeps only `VxMath` and `CK2`; `AUTO` (the default) retains
the existing per-module options. For example:

```bash
cmake --preset linux-x64-runtime "-DNEMO_MODULES=SdlInputManager;ParameterOperations;VirtoolsLoader;Logics"
```

See [module combinations](BUILD.md#module-combinations) for rendering, static
builds, dependency handling and application-owned presets.

Use `-DNEMO_X87=OFF` for native arithmetic or `-DNEMO_X87=SOFT` for portable
x87 emulation in VxMath and IVP, including IVP transcendental functions.
`HARD` selects the host x87 in IVP on 32-bit x86 and keeps VxMath's portable
model. The default `AUTO` uses the individual module settings. Switching
back to `AUTO` restores those settings without clearing the build directory.
Standalone IVP builds use `IVP_X87_ARITHMETIC` and
`IVP_X87_ARITHMETIC_TRANSCENDENTAL` independently of `NEMO_X87`.

For Android, pass `--x87 AUTO`, `--x87 OFF` or `--x87 SOFT` to
`android/build.py` when building native libraries. The AAR's CMake package
exports the VxMath setting used by that build.

Add NeMo2 to a CMake project and link the module targets your application uses:

```cmake
add_subdirectory(NeMo2)
target_link_libraries(MyApplication PRIVATE CK2 VxMath)
```

`NEMO_BUILD_STATIC` selects static libraries and modules; `NEMO_BUILD_TESTS`
enables the engine test suite. Both default to `OFF`. Module-specific options
remain available. Applications can use the `NEMO_RUNTIME_COMPONENT_MANIFEST`
global property to obtain the configured runtime module list.

Applications select their configuration namespace through
`VxSetUserConfigProfile` in `VxUserConfig.h`. The default namespace is `NeMo2`,
with `NEMO_USER_CONFIG_HOME` as an optional parent-directory override. See
[application configuration](BUILD.md#application-configuration) for startup and
TT integration.

## Tests and rendering tools

```bash
cmake --preset linux-x64-tests
cmake --build --preset linux-x64-tests-release
ctest --preset linux-x64-tests-release --output-on-failure
```

CI runs the changed modules' suites across the supported platform and linkage
combinations. Documentation and license changes skip compilation and tests. The Test workflow's
`gpu-debug` input captures rendering evidence for the GPU replay workflow.

[CONTEXT.md](CONTEXT.md) defines engine terms;
[docs/RENDERING.md](docs/RENDERING.md) covers rendering implementation.

## License

NeMo2 is licensed under [Apache 2.0](LICENSE). Each module provides its own license.
