#pragma once
#include "surface_data.hpp"

namespace face {
Json register_anatomy(Captures &views);
Json refine_surface(Mesh &mesh, Captures &views);
Json bind_photos(const Mesh &mesh, Captures &views);
} // namespace face
