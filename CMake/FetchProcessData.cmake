include(FetchContent)
message(CHECK_START "Making sure process data is available (download and extract if necessary)")
FetchContent_Declare(
  process_data
  URL        https://zenodo.org/records/10207811/files/pepper_data.tar.gz?download=1
  URL_HASH   MD5=403b975806cfac870a010080e2a6d194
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
