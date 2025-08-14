# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
# SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

foreach(tag h5edit h5show)
  set(script "pepper-${tag}")
  set(sources "pepper-${tag}.cpp")

  # Create an executable from the script file
  add_executable(${script} ${sources})

  # Link libraries
  target_link_libraries(${script} PRIVATE lheh5_labels)
  target_link_libraries(${script} PUBLIC HighFive)
  if (HepMC3_FOUND)
    target_link_libraries(${script} PUBLIC ${HEPMC3_LIBRARIES})
    target_link_libraries(${script} PUBLIC zstr::zstr)
  endif()

  # Install to the binary install path
  install(TARGETS ${script} DESTINATION bin)
endforeach()
