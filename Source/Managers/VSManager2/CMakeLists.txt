set(VSMANAGER2_SOURCES
    Plugin.cpp
    VSManager2.cpp
    VSManager2.h
    VSMVCrypt.h
    VSMConnectionManager2.cpp
    VSMConnectionManager2.h
    Behaviors/ConnectToServer.cpp
    Behaviors/ConnectToServerSecured.cpp
    Behaviors/Ping.cpp
    Behaviors/CheckConnection.cpp
    Behaviors/GetLocalHost.cpp
    Behaviors/DisconnectFromServer.cpp
    Behaviors/LookForLANServer.cpp
    Behaviors/GetNetworkTraffic.cpp
    Behaviors/SimulateLatency.cpp
)

function(vsm_target name form)
    add_library(${name} ${form} ${VSMANAGER2_SOURCES})
    target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_definitions(${name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    if(form STREQUAL "STATIC")
        set(crypt VCryptStatic)
        target_compile_definitions(${name} PRIVATE CK_LIB)
        target_link_libraries(${name} PRIVATE CK2Static VxMathStatic NK2Static)
    else()
        set(crypt VCrypt)
        target_link_libraries(${name} PRIVATE CK2 VxMath NK2)
    endif()
    if(TARGET ${crypt})
        target_link_libraries(${name} PRIVATE ${crypt} OpenSSL::Crypto)
        target_compile_definitions(${name} PRIVATE VSM_VCRYPT)
    endif()
    set_target_properties(${name} PROPERTIES OUTPUT_NAME vsmanager2 PREFIX ""
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
endfunction()
if(TARGET NK2)
    vsm_target(VSManager2 SHARED)
    install(TARGETS VSManager2 RUNTIME DESTINATION Managers COMPONENT Runtime
            LIBRARY DESTINATION Managers COMPONENT Runtime)
endif()
if(TARGET NK2Static)
    vsm_target(VSManager2Static STATIC)
    set_target_properties(VSManager2Static PROPERTIES OUTPUT_NAME vsmanager2Static)
endif()
