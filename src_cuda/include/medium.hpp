#pragma once

namespace cgfd3d {

enum class MediumKind : int {
  AcousticIso = 1,
  ElasticIso = 2,
  ElasticVti = 3,
  ElasticAniso = 4,
  ViscoelasticIso = 5
};

} // namespace cgfd3d
