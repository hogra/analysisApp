cmake_minimum_required(VERSION 3.10)
project(AnalysisApp)


set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
set(CMAKE_AUTOUIC ON)


find_package(Qt6 REQUIRED COMPONENTS Core Gui Widgets Charts)

find_package(Boost REQUIRED COMPONENTS math)

include_directories(${Boost_INCLUDE_DIRS})

add_executable(AnalysisApp
        main.cpp
        mainwindow.h
        mainwindow.cpp
        analysis.h
        analysis.cpp
        matrix.h
        matrix.cpp
        neldermead.h
        neldermead.cpp
)
configure_file(${CMAKE_SOURCE_DIR}/shapiro_coefficients.txt
        ${CMAKE_BINARY_DIR}/shapiro_coefficients.txt COPYONLY)

target_link_libraries(AnalysisApp PRIVATE
        Qt6::Core
        Qt6::Gui
        Qt6::Widgets
        Qt6::Charts
        ${Boost_LIBRARIES}
)
