// CPU point rasterizer. No point sampling, splatting, or hole filling.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <limits>

extern "C" void project_depth(const float* points, std::size_t count,
                              const double* m, const double* k,
                              int width, int height, float* depth) {
    std::fill(depth, depth + std::size_t(width) * height,
              std::numeric_limits<float>::infinity());
    for (std::size_t i = 0; i < count; ++i) {
        const double px = points[3*i], py = points[3*i+1], pz = points[3*i+2];
        const double x = m[0]*px + m[1]*py + m[2]*pz + m[3];
        const double y = m[4]*px + m[5]*py + m[6]*pz + m[7];
        const double z = m[8]*px + m[9]*py + m[10]*pz + m[11];
        if (!(z > 0.0001) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        const double denominator = k[6]*x + k[7]*y + k[8]*z;
        const double u = (k[0]*x + k[1]*y + k[2]*z) / denominator;
        const double v = (k[3]*x + k[4]*y + k[5]*z) / denominator;
        // Pixel centers are integers, nearest pixel rounds via floor(u + 0.5).
        if (!(u >= -0.5 && u < width-0.5 && v >= -0.5 && v < height-0.5)) continue;
        const auto index = std::size_t(std::floor(v+0.5))*width + int(std::floor(u+0.5));
        depth[index] = std::min(depth[index], static_cast<float>(z));
    }
}
