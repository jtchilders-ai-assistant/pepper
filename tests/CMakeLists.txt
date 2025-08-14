# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2023 Max Knobbe
# SPDX-FileCopyrightText: © 2023 Taylor Childers <taylor@jtchilders.com>
# SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

add_subdirectory(unit_tests)

if(PEPPER_ENABLE_INTEGRATION)
  add_subdirectory(system_tests)
endif()

if(PEPPER_ENABLE_COVERAGE)
    find_program(LCOV lcov)
    find_program(GENHTML genhtml)

    if(LCOV AND GENHTML)
        get_filename_component(BUILD_DIR_NAME ${CMAKE_BINARY_DIR} NAME)
        get_filename_component(INSTALL_DIR_NAME ${CMAKE_INSTALL_PREFIX} NAME)
        set(COVERAGE_EXCL '${BUILD_DIR_NAME}/*' '${INSTALL_DIR_NAME}/*'
          '*/tests/*' '*/bitmask/*' '*/tree/*' '*/boost/*' '*/cereal/*'
	  '*/empirical/*' '*/kokkos-install/*' '*/_deps/*')
        set(LCOV_FLAGS --quiet)
        if(CMAKE_SYSTEM_NAME MATCHES Darwin)
          set(LCOV_FLAGS ${LCOV_FLAGS} --ignore-errors inconsistent,inconsistent,usage,gcov,gcov)
        endif()
        add_custom_target(coverage
            COMMENT "Running coverage analysis with gcov/lcov..."
            COMMAND ${LCOV} --directory ${CMAKE_SOURCE_DIR} --no-external --capture --output-file coverage.info ${LCOV_FLAGS}
            COMMAND ${LCOV} --remove coverage.info --output-file coverage.info ${LCOV_FLAGS} ${COVERAGE_EXCL} || true
            COMMAND ${GENHTML} coverage.info --output-directory html ${LCOV_FLAGS}
            COMMAND ${CMAKE_COMMAND} -E echo "Coverage report generated in tests/html/index.html"
        )
        add_custom_target(cov-reset
            COMMENT "Resetting coverage data..."
            COMMAND find ${CMAKE_BINARY_DIR} -name "*.gcda" -delete
        )
    else()
        message(WARNING "lcov or genhtml not found, coverage target will be unavailable.")
    endif()
endif()
