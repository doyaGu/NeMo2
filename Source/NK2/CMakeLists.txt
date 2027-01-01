if(NOT TARGET OpenSSL::SSL)
    message(STATUS "[NK2] OpenSSL not found, secured connections disabled")
endif()

set(NK2_SOURCES
    VNKMessageBuffer.h
    VNKMessageBuffer.cpp
    VNKSocket.h
    VNKSocket.cpp
)

function(nk2_configure_target target)
    target_compile_features(${target} PUBLIC cxx_std_17)
    target_include_directories(${target} PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
    set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
    if(TARGET OpenSSL::SSL)
        target_link_libraries(${target} PRIVATE OpenSSL::SSL)
        target_compile_definitions(${target} PRIVATE NK2_OPENSSL)
        set_property(TARGET ${target} PROPERTY NK2_HAS_TLS TRUE)
        if(WIN32)
            target_link_libraries(${target} PRIVATE crypt32)
        endif()
    endif()
    if(WIN32)
        target_link_libraries(${target} PRIVATE ws2_32 iphlpapi)
    endif()
endfunction()

if(NEMO_RUNTIME_CK2_BUILD_SHARED)
    add_library(NK2 SHARED ${NK2_SOURCES})
    nk2_configure_target(NK2)
    target_link_libraries(NK2 PUBLIC VxMath)
    target_compile_definitions(NK2 PRIVATE NK2_EXPORTS)
    set_target_properties(NK2 PROPERTIES SOVERSION ${PROJECT_VERSION_MAJOR})
    if(WIN32)
        set_target_properties(NK2 PROPERTIES OUTPUT_NAME nk2 ARCHIVE_OUTPUT_NAME NK2)
    endif()
    install(TARGETS NK2
            RUNTIME DESTINATION Bin COMPONENT Runtime
            LIBRARY DESTINATION Bin COMPONENT Runtime NAMELINK_COMPONENT Development
            ARCHIVE DESTINATION lib COMPONENT Development)
endif()

if(NEMO_RUNTIME_CK2_BUILD_STATIC)
    add_library(NK2Static STATIC ${NK2_SOURCES})
    nk2_configure_target(NK2Static)
    target_link_libraries(NK2Static PUBLIC VxMathStatic)
    target_compile_definitions(NK2Static PUBLIC NK2_STATIC)
    install(TARGETS NK2Static ARCHIVE DESTINATION lib COMPONENT Development)
endif()

install(FILES VNKMessageBuffer.h VNKSocket.h DESTINATION include COMPONENT Development)
