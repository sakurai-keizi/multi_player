cmake_minimum_required(VERSION 3.16)
project(multi_player CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(PkgConfig REQUIRED)
find_package(Threads REQUIRED)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET
  libavformat libavcodec libavutil libswscale libswresample)
pkg_check_modules(SDL2 REQUIRED IMPORTED_TARGET sdl2)

add_executable(multi_player
  src/main.cpp
  src/player.cpp
  src/draw.cpp)

target_link_libraries(multi_player PRIVATE
  PkgConfig::FFMPEG PkgConfig::SDL2 Threads::Threads)

if(MSVC)
  # ソース中の日本語メッセージを正しく扱うため
  target_compile_options(multi_player PRIVATE /utf-8)
else()
  target_compile_options(multi_player PRIVATE -Wall -Wextra)
endif()
