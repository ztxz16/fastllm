# Compare direct dependencies only. The selected inference backend has its own runtime libraries.
execute_process(COMMAND "${READELF}" -d "${SERVER}" OUTPUT_VARIABLE dynamic
                COMMAND_ERROR_IS_FATAL ANY)
if(dynamic MATCHES "\\(NEEDED\\)[^\n]*\\[lib(boost[^]]*|curl|crypto|ssl|icu[^]]*|sentencepiece[^]]*|z)\\.so")
    message(FATAL_ERROR "Native server depends on an external frontend library: ${CMAKE_MATCH_0}")
endif()
