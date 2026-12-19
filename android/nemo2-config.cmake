# Consumer configuration for an unpacked NeMo2 Android AAR.
if (NOT ANDROID OR NOT ANDROID_ABI STREQUAL "arm64-v8a" OR NOT ANDROID_STL STREQUAL "c++_shared")
    message(FATAL_ERROR "NeMo2 requires Android arm64-v8a and c++_shared")
endif ()
foreach (name IN ITEMS SDL3 VxMath CK2 nemo_android)
    if (NOT TARGET nemo2::${name})
        add_library(nemo2::${name} SHARED IMPORTED)
        set_target_properties(nemo2::${name} PROPERTIES
            IMPORTED_LOCATION "${CMAKE_CURRENT_LIST_DIR}/jni/${ANDROID_ABI}/lib${name}.so"
            INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_LIST_DIR}/prefab/modules/${name}/include")
    endif ()
endforeach ()
target_link_libraries(nemo2::nemo_android INTERFACE nemo2::CK2)
target_link_libraries(nemo2::CK2 INTERFACE nemo2::VxMath)
target_link_libraries(nemo2::VxMath INTERFACE nemo2::SDL3)
target_compile_definitions(nemo2::VxMath INTERFACE
    VXMATH_ENABLE_X87_EMULATION=1 VX_BACKEND_SDL3=1 VX_SIMD_USE_SIMDE=1)
target_compile_options(nemo2::VxMath INTERFACE -ffp-contract=off -fno-strict-aliasing)
