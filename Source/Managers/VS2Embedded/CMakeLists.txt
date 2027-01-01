set(VSSERVER2_SOURCES VSServer2.h VSServer2.cpp VSSession2.cpp VSObject2.cpp)

if(TARGET NK2)
    add_library(VSServer2 STATIC ${VSSERVER2_SOURCES})
    set_target_properties(VSServer2 PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(VSServer2 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(VSServer2 PUBLIC NK2)
endif()

set(VS2EMBEDDED_SOURCES
    Plugin.cpp
    VSEmbeddedManager.cpp
    VSEmbeddedManager.h
    Behaviors/StartEmbeddedServer.cpp
    Behaviors/StopEmbeddedServer.cpp
    Behaviors/IsEmbeddedServerRunning.cpp
    Behaviors/GetNetworkInterfaces.cpp
    Behaviors/ConnectToEmbeddedServer.cpp
)

function(vse_target name form)
    add_library(${name} ${form} ${VS2EMBEDDED_SOURCES})
    target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../VSManager2")
    target_compile_definitions(${name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    if(form STREQUAL "STATIC")
        target_sources(${name} PRIVATE ${VSSERVER2_SOURCES})
        target_compile_definitions(${name} PRIVATE CK_LIB)
        target_link_libraries(${name} PRIVATE CK2Static VxMathStatic NK2Static)
    else()
        target_link_libraries(${name} PRIVATE CK2 VxMath VSServer2)
    endif()
    set_target_properties(${name} PROPERTIES OUTPUT_NAME vs2_embedded PREFIX ""
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
endfunction()
if(TARGET NK2)
    vse_target(VS2Embedded SHARED)
    install(TARGETS VS2Embedded RUNTIME DESTINATION Managers COMPONENT Runtime
            LIBRARY DESTINATION Managers COMPONENT Runtime)
endif()
if(TARGET NK2Static)
    vse_target(VS2EmbeddedStatic STATIC)
    set_target_properties(VS2EmbeddedStatic PROPERTIES OUTPUT_NAME vs2_embeddedStatic)
endif()
