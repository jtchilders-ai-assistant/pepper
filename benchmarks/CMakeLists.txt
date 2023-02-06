# define and configure benchmarks driver
set(SHELL /bin/bash)
set(DRIVER ${PROJECT_BINARY_DIR}/benchmarks/driver.sh)
configure_file (
  "${PROJECT_SOURCE_DIR}/benchmarks/driver.sh.in"
  "${DRIVER}"
  @ONLY
)

# define tests, including reference cross section results
add_test(
  du_du_partonic
  /bin/sh ${DRIVER}
  du_du_partonic 1700.57 1.17144)

# label tests as a benchmark to exclude them from the tests target
set_tests_properties(du_du_partonic PROPERTIES LABELS benchmark)

# define custom benchmarks target
add_custom_target(benchmarks
  COMMAND ${CMAKE_CTEST_COMMAND} -L benchmark
  DEPENDS pepper
)
