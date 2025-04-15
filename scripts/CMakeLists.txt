# scripts/CMakeLists.txt

# Create an executable from the script file
add_executable(pepper-h5show pepper-h5show.cpp)

# Link libraries
target_link_libraries(pepper-h5show PRIVATE pepper_labels)
target_link_libraries(pepper-h5show PUBLIC HighFive)

# Install to the binary install path
install(TARGETS pepper-h5show DESTINATION bin)
