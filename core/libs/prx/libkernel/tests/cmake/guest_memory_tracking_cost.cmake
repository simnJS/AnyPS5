if(BUILD_TESTING AND WIN32)
    add_test_executable(guest_memory_tracking_cost_tests ${LIBS_INCLUDE_DIR}/tests/GuestMemoryTrackingCost.cpp)
    target_include_directories(guest_memory_tracking_cost_tests PRIVATE ${LIBS_INCLUDE_DIR})
    target_link_libraries(guest_memory_tracking_cost_tests PRIVATE libkernel libc)
    configure_windows_unwind(guest_memory_tracking_cost_tests)
    add_test(NAME guest_memory_tracking_cost COMMAND guest_memory_tracking_cost_tests)
    set_tests_properties(guest_memory_tracking_cost PROPERTIES TIMEOUT 30 ENVIRONMENT_MODIFICATION
        "PATH=path_list_prepend:$<TARGET_FILE_DIR:libkernel>")
endif()
