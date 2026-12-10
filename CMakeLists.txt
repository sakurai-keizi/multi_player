cmake_minimum_required(VERSION 3.16)
project(multi_player CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(PkgConfig REQUIRED)
find_package(Threads REQUIRED)
# AVChannelLayout / swr_alloc_set_opts2 は FFmpeg 5.1、SDL_RenderGeometry は SDL 2.0.18 から
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET
  libavformat>=59.27.100 libavcodec>=59.37.100 libavutil>=57.28.100
  libswscale>=6.7.100 libswresample>=4.7.100)
pkg_check_modules(SDL2 REQUIRED IMPORTED_TARGET sdl2>=2.0.18)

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
