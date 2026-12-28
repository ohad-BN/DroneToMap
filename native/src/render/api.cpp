#include "core/error.h"
#include "d2m/native.h"
#include "render/gradients.h"
#include "render/renderer.h"

#include <cstring>

struct D2mRenderer {
    d2m::Renderer impl;
};

namespace {

static_assert(sizeof(D2mCamera) == sizeof(d2m::Camera));

d2m::Camera to_camera(const D2mCamera* c) {
    d2m::require(c != nullptr, "null camera");
    d2m::require(c->width > 0 && c->height > 0 && c->fx > 0.0f && c->fy > 0.0f, "invalid camera size or focal length");
    d2m::require(c->near_z > 0.0f && c->far_z > c->near_z, "camera needs 0 < near_z < far_z");
    d2m::Camera cam;
    std::memcpy(&cam, c, sizeof(cam));
    return cam;
}

d2m::SplatParams to_splats(const float* geometry, const float* colour, int32_t count, int32_t sh_degree) {
    d2m::require(geometry && colour, "null splat pointer");
    d2m::require(count > 0, "no splats");
    d2m::require(sh_degree >= 0 && sh_degree <= 3, "sh_degree must be 0..3");
    return {geometry, colour, count};
}

}  // namespace

int d2m_renderer_create(D2mRenderer** out) {
    return d2m::guarded([&] {
        d2m::require(out != nullptr, "null output");
        *out = new D2mRenderer();
    });
}

void d2m_renderer_destroy(D2mRenderer* renderer) { delete renderer; }

int d2m_render(D2mRenderer* renderer, const float* geometry, const float* colour, int32_t count, const D2mCamera* camera,
               int32_t sh_degree, const uint8_t* active_tiles, float* out_rgb, float* out_alpha) {
    return d2m::guarded([&] {
        d2m::require(renderer && out_rgb && out_alpha, "null pointer");
        renderer->impl.render(to_splats(geometry, colour, count, sh_degree), to_camera(camera), sh_degree, active_tiles,
                              out_rgb, out_alpha);
    });
}

int d2m_render_backward(D2mRenderer* renderer, const float* geometry, const float* colour, int32_t count,
                        const D2mCamera* camera, int32_t sh_degree, const float* rgb, const float* alpha,
                        const float* d_rgb, const float* d_alpha, const float* error, float* out_geometry,
                        float* out_colour, float* out_pose) {
    return d2m::guarded([&] {
        d2m::require(renderer && rgb && alpha && d_rgb && out_geometry && out_colour && out_pose, "null pointer");
        const auto splats = to_splats(geometry, colour, count, sh_degree);
        renderer->impl.backward(rgb, alpha, d_rgb, d_alpha, error);
        d2m::write_gradients(renderer->impl, splats, to_camera(camera), sh_degree, out_geometry, out_colour, out_pose);
    });
}

int d2m_renderer_stats(const D2mRenderer* renderer, D2mRenderStats* out) {
    return d2m::guarded([&] {
        d2m::require(renderer && out, "null pointer");
        *out = {renderer->impl.visible(), renderer->impl.intersections(), renderer->impl.memory_bytes()};
    });
}
