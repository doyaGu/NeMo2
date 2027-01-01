set(VCRYPT_SOURCES VCrypt.h VCrypt.cpp VRijndael.h VCryptFile.cpp Base64.h Base64.cpp)

function(vcrypt_target name form)
    add_library(${name} ${form} ${VCRYPT_SOURCES})
    target_include_directories(${name} PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
    set_target_properties(${name} PROPERTIES POSITION_INDEPENDENT_CODE ON
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
endfunction()

if(NEMO_RUNTIME_CK2_BUILD_SHARED)
    vcrypt_target(VCrypt SHARED)
    target_link_libraries(VCrypt PRIVATE OpenSSL::Crypto)
    target_compile_definitions(VCrypt PRIVATE VCRYPT_EXPORTS)
    set_target_properties(VCrypt PROPERTIES SOVERSION ${PROJECT_VERSION_MAJOR})
    install(TARGETS VCrypt
            RUNTIME DESTINATION Bin COMPONENT Runtime
            LIBRARY DESTINATION Bin COMPONENT Runtime NAMELINK_COMPONENT Development
            ARCHIVE DESTINATION lib COMPONENT Development)
endif()

if(NEMO_RUNTIME_CK2_BUILD_STATIC)
    vcrypt_target(VCryptStatic STATIC)
    target_link_libraries(VCryptStatic PUBLIC OpenSSL::Crypto)
    target_compile_definitions(VCryptStatic PUBLIC VCRYPT_STATIC)
    install(TARGETS VCryptStatic ARCHIVE DESTINATION lib COMPONENT Development)
endif()

install(FILES VCrypt.h Base64.h DESTINATION include COMPONENT Development)

if(BUILD_TESTING AND TARGET VCrypt AND NOT CMAKE_CROSSCOMPILING)
    add_executable(vcrypt_files tests/FileTests.cpp)
    target_compile_features(vcrypt_files PRIVATE cxx_std_17)
    target_compile_definitions(vcrypt_files PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_link_libraries(vcrypt_files PRIVATE VCrypt)
    set_target_properties(vcrypt_files PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME vcrypt_files COMMAND vcrypt_files)
endif()
