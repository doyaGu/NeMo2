# C++ conventions

These rules apply to NeMo2 runtime libraries, managers, rasterizers, file
readers, official building blocks, the Android native host, and public headers.
They also apply when a component is built on its own.

## Language and dependencies

- Require C++11, disable compiler extensions and set the standard on each
  runtime target. Keep the parent project's language settings intact. Use
  C++98 syntax when it expresses the same operation clearly. Prefer explicit
  types, simple loops and ordinary functions. Use C++11 where it provides
  necessary semantics, such as move ownership, deleted copy operations,
  compile-time checks, synchronization and type-safe callbacks.
- Keep the public headers usable by a C++11 translation unit. Account for
  consumers building in newer modes. Inline definitions, static data and
  templates must have compatible linkage across those modes.
- Do not use standard containers, standard strings, STL algorithms, streams
  or filesystem in runtime code. This includes dependencies pulled in by
  other headers. Use the engine's XArray, XClassArray, hash tables, XString,
  XText, XSort, XMin, XMax and file APIs. Choose storage according to element
  lifetime, alignment and ownership. Preserve ordering on ties and NaNs.
- C library functions and low-level C++ facilities are allowed. Examples
  include placement new, type traits, numeric limits, atomics, mutexes and
  move operations. Use ownership utilities only for real lifetime needs,
  such as keeping submitted GPU work alive. Keep them out of exported ABI.
- Do not use anonymous namespaces. Give file-local functions and mutable
  data internal linkage with static. Use distinct module-specific names for
  private types or a named namespace when several files share implementation
  details. Avoid namespace imports in headers.

## Style and behavior

- Follow the surrounding file's brace convention. Use four spaces for new
  indentation, existing CK, Vx and X type names, PascalCase function names
  and the existing member prefixes. Keep exported names, calling conventions,
  field order, sizes, ownership and error behavior stable.
- Keep game-specific code in game repositories. Share algorithms across
  platforms. Put platform differences in the relevant backend. Maintain
  both scalar and SIMD paths for optimized operations and dispatch once per
  batch. Preserve existing extensions and portable fallbacks.
- Match recorded x87 results bit for bit when emulation is active. Otherwise
  check operation order, branches, degeneracies and observable results.
  Hardware reciprocal estimates may differ in low bits. Test bounds and
  edge cases without relying on a particular CPU's estimate.
- When changing a hot path, measure representative input sizes in optimized
  builds, including small batches. Check allocation count, alignment and
  last-element reads. Document unusual rounding or compatibility choices
  where they affect the implementation.

## Tests, tools and third-party code

Tests and tools can use the standard library and request a newer standard
privately. Include their own dependencies. Keep diagnostic stream and path
adapters in VxMath/tools/include. The runtime headers and build requirements
must remain independent of those adapters. Leave third-party source and
build requirements under upstream control.

Run `python3 -B .github/scripts/check_runtime_cpp.py` from a checkout with
initialized submodules. This checks common forbidden includes and symbols
and detects anonymous namespaces. It supplements compilation and review.
Build both runtime and static presets and exercise the relevant tests. For
math changes also use a build with `VXMATH_ENABLE_SIMD=OFF` and
`VXMATH_SIMD_LEVEL=NONE`. Verify installed header consumers in C++11 mode.
