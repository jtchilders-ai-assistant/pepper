# scripts/CMakeLists.txt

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
