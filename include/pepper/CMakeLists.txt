install(FILES
  helicity_treatment.h
  pepper.h
  policies.h
  process.h
  vec4.h
  initialization_settings.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/pepper)

set(PEPPER_INSTALL_DATADIR "${CMAKE_INSTALL_FULL_DATADIR}")
configure_file (
  "${PROJECT_SOURCE_DIR}/config.h.in"
  "${PROJECT_BINARY_DIR}/include/pepper/config.h"
  )
install(FILES "${PROJECT_BINARY_DIR}/include/pepper/config.h"
        DESTINATION include/pepper)
