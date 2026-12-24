#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include "torch_tensor.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_cuda, m) {
  m.doc() = "CUDA kernels for the cgfd3d curvilinear-grid elastic wave solver";
  m.attr("ABI_VERSION") = 1;
}
