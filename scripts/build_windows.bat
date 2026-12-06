@echo off
rem Build and test TINY9 with CMake + MSVC (run from the project root).
cmake -S . -B build || exit /b 1
cmake --build build --config Release || exit /b 1
ctest --test-dir build -C Release --output-on-failure || exit /b 1
echo.
echo Built: build\Release\tiny9.exe
