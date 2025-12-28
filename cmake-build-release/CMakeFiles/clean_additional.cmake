# Additional clean files
cmake_minimum_required(VERSION 3.16)

if("${CONFIG}" STREQUAL "" OR "${CONFIG}" STREQUAL "Release")
  file(REMOVE_RECURSE
  "AnalysisApp_autogen"
  "CMakeFiles\\AnalysisApp_autogen.dir\\AutogenUsed.txt"
  "CMakeFiles\\AnalysisApp_autogen.dir\\ParseCache.txt"
  )
endif()
