include(FetchContent)
message(CHECK_START "Making sure process data is available (download and extract if necessary)")
FetchContent_Declare(
  process_data
  URL        https://www.theorie.physik.uni-goettingen.de/~max.knobbe/pepper_data/for_taylor/pepper_data.tar.gz
  URL_HASH   MD5=9ba9f3469874c0b9b40c4bf2f57aaf54
  SOURCE_DIR data
  DOWNLOAD_EXTRACT_TIMESTAMP true
  )
cmake_policy(PUSH)
cmake_policy(SET CMP0135 OLD)
FetchContent_MakeAvailable(process_data)
cmake_policy(POP)
message(CHECK_PASS "done")
install(
  DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/data/"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/pepper_data"
  MESSAGE_NEVER
  )

