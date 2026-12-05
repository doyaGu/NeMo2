# File naming for loadable engine modules assembled by the aggregator.
#
# CK2 discovers render engines, managers, readers and building blocks by
# scanning their directories, so each module ships as exactly one file with the
# same base name on every platform: CK2_3D.dll, CK2_3D.dylib and CK2_3D.so.
# Linked core libraries (VxMath, CK2) keep the platform prefix and SONAME.
include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/NeMo2Modules.cmake")

function(nemo_apply_loadable_module_naming)
    foreach (module IN LISTS _nemo_render_modules _nemo_manager_modules
            _nemo_plugin_modules _nemo_bb_modules)
        if (NOT TARGET ${module})
            continue()
        endif ()
        get_target_property(aliased ${module} ALIASED_TARGET)
        if (aliased)
            continue()
        endif ()
        get_target_property(type ${module} TYPE)
        if (NOT type MATCHES "^(SHARED|MODULE)_LIBRARY$")
            continue()
        endif ()
        set_target_properties(${module} PROPERTIES PREFIX "")
        # Without VERSION/SOVERSION no versioned files or symlinks are produced.
        set_property(TARGET ${module} PROPERTY VERSION)
        set_property(TARGET ${module} PROPERTY SOVERSION)
    endforeach ()
endfunction()

nemo_apply_loadable_module_naming()
