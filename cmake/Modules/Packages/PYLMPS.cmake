enable_language(C)

find_package(HDF5 REQUIRED)
target_include_directories(lammps PUBLIC ${HDF5_INCLUDE_DIRS})
target_link_libraries(lammps PRIVATE ${HDF5_LIBRARIES})

# fix python/chunk uses the Python C API and the numpy C API
# (numpy/arrayobject.h). The numpy include directory is taken from the numpy
# of the same python interpreter that the PYTHON package found
# (numpy.get_include()), so no CPLUS_INCLUDE_PATH is needed.
if(NOT PKG_PYTHON)
  message(FATAL_ERROR "Package PYLMPS requires package PYTHON (fix python/chunk)")
endif()
find_package(Python REQUIRED COMPONENTS Interpreter Development NumPy)
target_link_libraries(lammps PRIVATE Python::NumPy)
message(STATUS "PYLMPS: numpy ${Python_NumPy_VERSION} include dir: ${Python_NumPy_INCLUDE_DIRS}")
