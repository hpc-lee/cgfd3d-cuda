#pragma once

#include <pybind11/pybind11.h>

#include <cstdint>
#include <vector>

namespace py = pybind11;

namespace cgfd3d {
namespace bindings {

// Wrap a C++ float buffer in a PyTorch CPU float32 tensor through pybind11's
// array ownership (zero-copy conversion on the Python side).
py::object vec_to_tensor(const std::vector<float>& data,
                         const std::vector<int64_t>& shape);

} // namespace bindings
} // namespace cgfd3d
