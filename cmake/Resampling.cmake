# The bundled double implementation reuses a float-source header with
# '#define float double', but that does not remove rounded 'f' literals.
# Generate a private double-only header so 3/5-radix postfilter FFTs retain
# double accuracy. The vendor files and the float implementation stay intact.
set(PFFFT_DOUBLE_BUILD "${CMAKE_CURRENT_BINARY_DIR}/pffft-double")
file(MAKE_DIRECTORY "${PFFFT_DOUBLE_BUILD}")
file(READ "${MCRNET_R8BRAIN_ROOT}/fft/pffft_priv_impl.h" PFFFT_DOUBLE_CODE)
string(REGEX REPLACE "(^|[^A-Za-z0-9_])(([0-9]+\\.[0-9]*|\\.[0-9]+)([eE][-+]?[0-9]+)?)f" "\\1\\2" PFFFT_DOUBLE_CODE "${PFFFT_DOUBLE_CODE}")
file(CONFIGURE OUTPUT "${PFFFT_DOUBLE_BUILD}/pffft_priv_impl.h" CONTENT "${PFFFT_DOUBLE_CODE}" @ONLY)
configure_file("${MCRNET_R8BRAIN_ROOT}/fft/pffft_double.c" "${PFFFT_DOUBLE_BUILD}/pffft_double.c" COPYONLY)
add_library(MCRNetR8brain STATIC "${PFFFT_DOUBLE_BUILD}/pffft_double.c")
target_include_directories(MCRNetR8brain SYSTEM PRIVATE "${MCRNET_R8BRAIN_ROOT}/fft")
target_include_directories(MCRNetR8brain SYSTEM PUBLIC "${MCRNET_R8BRAIN_ROOT}")
target_compile_definitions(MCRNetR8brain PUBLIC
    PFFFT_ENABLE_NEON=1 R8B_EXTFFT=0 R8B_PFFFT_DOUBLE=1)
set_source_files_properties("${PFFFT_DOUBLE_BUILD}/pffft_double.c" PROPERTIES
    COMPILE_OPTIONS "$<$<COMPILE_LANG_AND_ID:C,AppleClang,Clang,GNU>:-w>;$<$<COMPILE_LANG_AND_ID:C,MSVC>:/W0>")

add_library(MCRNetPffft STATIC "${MCRNET_R8BRAIN_ROOT}/fft/pffft.c")
target_include_directories(MCRNetPffft SYSTEM PUBLIC "${MCRNET_R8BRAIN_ROOT}/fft")
target_compile_definitions(MCRNetPffft PRIVATE PFFFT_ENABLE_NEON=1)
