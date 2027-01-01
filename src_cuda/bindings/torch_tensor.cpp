#include "torch_tensor.hpp"

#include <pybind11/numpy.h>

#include <cstring>
#include <stdexcept>
#include <string>

namespace cgfd3d {
namespace bindings {

namespace {
py::object torch_as_tensor() {
  static py::object* fn =
      new py::object(py::module_::import("torch").attr("as_tensor"));
  return *fn;
}
} // namespace

py::object vec_to_tensor(const std::vector<float>& data,
                         const std::vector<int64_t>& shape) {
  int64_t expected = 1;
  for (int64_t d : shape) expected *= d;
  if (expected != static_cast<int64_t>(data.size())) {
    std::string shp = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
      if (i) shp += ",";
      shp += std::to_string(shape[i]);
    }
    shp += "]";
    throw std::runtime_error(
        "vec_to_tensor: data/shape size mismatch: data=" +
        std::to_string(data.size()) + ", shape=" + shp);
  }
  py::array_t<float> arr(shape);
  if (!data.empty()) {
    std::memcpy(arr.mutable_data(), data.data(), data.size() * sizeof(float));
  }
  return torch_as_tensor()(arr);
}

} // namespace bindings
} // namespace cgfd3d
