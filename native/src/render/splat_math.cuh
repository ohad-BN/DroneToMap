// Projection of one 3D Gaussian and spherical-harmonic colour.
//
// A Gaussian with rotation Q and standard deviations s has the camera-space factor M = R Q diag(s),
// so its image covariance is A A^T with A = J M (J: Jacobian of the pinhole projection), plus
// kBlur on the diagonal (Mip-Splatting's screen-space filter). The backward pass differentiates
// that factorisation directly instead of going through the 3D covariance.
#pragma once

#include <cuda_runtime.h>

#include <math.h>

namespace d2m {

constexpr int kGeometry = 11;     // mean 3, quaternion 4 (w x y z, raw), log scale 3, opacity logit 1
constexpr int kColour = 48;       // 16 spherical-harmonic coefficients x RGB
constexpr float kBlur = 0.3f;     // pixels^2
constexpr float kMinAlpha = 1.0f / 255.0f;
constexpr float kMaxAlpha = 0.999f;
constexpr float kMinTransmittance = 1e-4f;

struct Camera {
    float r[9];       // world to camera, row major
    float t[3];
    float fx, fy, cx, cy;  // pixel i covers [i, i + 1)
    int width, height;
    float near_z, far_z;
};

struct Vec3 {
    float x, y, z;
};

__host__ __device__ inline float sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }
__host__ __device__ inline float clampf(float v, float lo, float hi) { return fminf(fmaxf(v, lo), hi); }

__device__ inline Vec3 to_camera(const Camera& cam, const float* p) {
    return {cam.r[0] * p[0] + cam.r[1] * p[1] + cam.r[2] * p[2] + cam.t[0],
            cam.r[3] * p[0] + cam.r[4] * p[1] + cam.r[5] * p[2] + cam.t[1],
            cam.r[6] * p[0] + cam.r[7] * p[1] + cam.r[8] * p[2] + cam.t[2]};
}

// Row-major rotation of a unit quaternion.
__device__ inline void quat_to_matrix(const float q[4], float m[9]) {
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    m[0] = 1.0f - 2.0f * (y * y + z * z);
    m[1] = 2.0f * (x * y - w * z);
    m[2] = 2.0f * (x * z + w * y);
    m[3] = 2.0f * (x * y + w * z);
    m[4] = 1.0f - 2.0f * (x * x + z * z);
    m[5] = 2.0f * (y * z - w * x);
    m[6] = 2.0f * (x * z - w * y);
    m[7] = 2.0f * (y * z + w * x);
    m[8] = 1.0f - 2.0f * (x * x + y * y);
}

__device__ inline float splat_scale(float log_scale) { return expf(clampf(log_scale, -12.0f, 4.0f)); }

struct Projection {
    Vec3 c;            // centre, camera space
    float q[4], inv_q_norm;
    float s[3];
    float b[9];        // R Q
    float m[9];        // R Q diag(s)
    float ux, uy;      // x / z, y / z, limited for splats far outside the view
    bool ux_free, uy_free;
    float a[6];        // J M, 2 x 3
    float sxx, sxy, syy;  // image covariance with blur
    float cxx, cxy, cyy;  // its inverse
    float inv_det;
    float compensation;   // opacity factor that undoes the energy the blur adds
    float mx, my;
};

// geometry: mean, quaternion, log scale, opacity. Returns false behind the camera or when degenerate.
__device__ inline bool project_splat(const Camera& cam, const float* geometry, Projection& p) {
    p.c = to_camera(cam, geometry);
    if (!(p.c.z >= cam.near_z && p.c.z <= cam.far_z)) return false;

    const float* q = geometry + 3;
    p.inv_q_norm = 1.0f / fmaxf(sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]), 1e-8f);
    for (int i = 0; i < 4; ++i) p.q[i] = q[i] * p.inv_q_norm;
    float rot[9];
    quat_to_matrix(p.q, rot);
    for (int k = 0; k < 3; ++k) p.s[k] = splat_scale(geometry[7 + k]);
    for (int i = 0; i < 3; ++i) {
        for (int k = 0; k < 3; ++k) {
            const float v = cam.r[3 * i] * rot[k] + cam.r[3 * i + 1] * rot[3 + k] + cam.r[3 * i + 2] * rot[6 + k];
            p.b[3 * i + k] = v;
            p.m[3 * i + k] = v * p.s[k];
        }
    }

    const float iz = 1.0f / p.c.z;
    const float x = p.c.x * iz, y = p.c.y * iz;
    // The linearised projection blows up off-axis: evaluate its slope at most 30% outside the image.
    const float mx = 0.15f * cam.width / cam.fx, my = 0.15f * cam.height / cam.fy;
    p.ux = clampf(x, -cam.cx / cam.fx - mx, (cam.width - cam.cx) / cam.fx + mx);
    p.uy = clampf(y, -cam.cy / cam.fy - my, (cam.height - cam.cy) / cam.fy + my);
    p.ux_free = p.ux == x;
    p.uy_free = p.uy == y;
    const float jx = cam.fx * iz, jy = cam.fy * iz;
    for (int k = 0; k < 3; ++k) {
        p.a[k] = jx * (p.m[k] - p.ux * p.m[6 + k]);
        p.a[3 + k] = jy * (p.m[3 + k] - p.uy * p.m[6 + k]);
    }
    const float xx = p.a[0] * p.a[0] + p.a[1] * p.a[1] + p.a[2] * p.a[2];
    const float xy = p.a[0] * p.a[3] + p.a[1] * p.a[4] + p.a[2] * p.a[5];
    const float yy = p.a[3] * p.a[3] + p.a[4] * p.a[4] + p.a[5] * p.a[5];
    p.sxx = xx + kBlur;
    p.sxy = xy;
    p.syy = yy + kBlur;
    const float det = p.sxx * p.syy - xy * xy;
    if (!(det > 0.0f)) return false;
    p.inv_det = 1.0f / det;
    p.cxx = p.syy * p.inv_det;
    p.cxy = -p.sxy * p.inv_det;
    p.cyy = p.sxx * p.inv_det;
    p.compensation = sqrtf(fmaxf(xx * yy - xy * xy, 0.0f) * p.inv_det);
    p.mx = cam.fx * x + cam.cx;
    p.my = cam.fy * y + cam.cy;
    return true;
}

// What the rasterizer sums per splat over its pixels, with g = dL/dsigma and d = centre - pixel.
struct RasterSums {
    float g;             // sum g
    float gx, gy;        // sum g d
    float gxx, gxy, gyy;  // sum g d d^T
    float rgb[3];        // dL/dcolour
};
constexpr int kRasterSums = 9;

// Writes dL/d(geometry) and adds dL/d(rotation about, translation of) the camera frame to pose[6].
__device__ inline void project_splat_backward(
    const Camera& cam, const Projection& p, float opacity, const RasterSums& sums, float grad[kGeometry], float pose[6]) {
    // dL/d(centre) and dL/d(covariance): sigma = d^T C d / 2, C = S^-1, dL/dS = -C (sum g d d^T / 2) C.
    const float gmx = p.cxx * sums.gx + p.cxy * sums.gy;
    const float gmy = p.cxy * sums.gx + p.cyy * sums.gy;
    const float hxx = p.cxx * sums.gxx + p.cxy * sums.gxy, hxy = p.cxx * sums.gxy + p.cxy * sums.gyy;
    const float hyx = p.cxy * sums.gxx + p.cyy * sums.gxy, hyy = p.cxy * sums.gxy + p.cyy * sums.gyy;
    float vxx = -0.5f * (hxx * p.cxx + hxy * p.cxy);
    float vxy = -0.5f * (hxx * p.cxy + hxy * p.cyy);
    float vyy = -0.5f * (hyx * p.cxy + hyy * p.cyy);

    // alpha = opacity * compensation * exp(-sigma), so dL/d(log opacity) = dL/d(log compensation) = -sum g.
    const float v_log = -sums.g;
    // d log(compensation) / dS = (S0^-1 - S^-1) / 2 with S0 the covariance before blur. Multiplying S0^-1's
    // determinant out keeps it finite only while S0 is; sub-pixel splats are capped instead.
    const float det0 = p.compensation * p.compensation / p.inv_det;
    if (det0 > 1e-12f) {
        const float i0 = 1.0f / det0;
        vxx += 0.5f * v_log * ((p.syy - kBlur) * i0 - p.cxx);
        vxy += 0.5f * v_log * (-p.sxy * i0 - p.cxy);
        vyy += 0.5f * v_log * ((p.sxx - kBlur) * i0 - p.cyy);
    }

    // S = A A^T, A = J M.
    float va[6];
    for (int k = 0; k < 3; ++k) {
        va[k] = 2.0f * (vxx * p.a[k] + vxy * p.a[3 + k]);
        va[3 + k] = 2.0f * (vxy * p.a[k] + vyy * p.a[3 + k]);
    }
    const float iz = 1.0f / p.c.z;
    const float jx = cam.fx * iz, jy = cam.fy * iz;
    float vm[9];
    float row_x = 0.0f, row_y = 0.0f, scale_x = 0.0f, scale_y = 0.0f;
    for (int k = 0; k < 3; ++k) {
        vm[k] = jx * va[k];
        vm[3 + k] = jy * va[3 + k];
        vm[6 + k] = -p.ux * vm[k] - p.uy * vm[3 + k];
        row_x += vm[k] * p.m[6 + k];
        row_y += vm[3 + k] * p.m[6 + k];
        scale_x += va[k] * p.a[k];
        scale_y += va[3 + k] * p.a[3 + k];
    }
    // dL/d(centre in camera space): through the pixel position, 1 / z, and the slope (x / z, y / z).
    const float vux = cam.fx * gmx - (p.ux_free ? row_x : 0.0f);
    const float vuy = cam.fy * gmy - (p.uy_free ? row_y : 0.0f);
    Vec3 vc;
    vc.x = vux * iz;
    vc.y = vuy * iz;
    vc.z = -iz * (vux * p.c.x * iz + vuy * p.c.y * iz + scale_x + scale_y);

    grad[0] = cam.r[0] * vc.x + cam.r[3] * vc.y + cam.r[6] * vc.z;
    grad[1] = cam.r[1] * vc.x + cam.r[4] * vc.y + cam.r[7] * vc.z;
    grad[2] = cam.r[2] * vc.x + cam.r[5] * vc.y + cam.r[8] * vc.z;

    float vq[9];  // dL/dQ = R^T vm diag(s)
    for (int i = 0; i < 3; ++i) {
        for (int k = 0; k < 3; ++k) {
            vq[3 * i + k] = (cam.r[i] * vm[k] + cam.r[3 + i] * vm[3 + k] + cam.r[6 + i] * vm[6 + k]) * p.s[k];
        }
    }
    const float w = p.q[0], x = p.q[1], y = p.q[2], z = p.q[3];
    const float dq[4] = {
        2.0f * (x * (vq[7] - vq[5]) + y * (vq[2] - vq[6]) + z * (vq[3] - vq[1])),
        2.0f * (y * (vq[1] + vq[3]) + z * (vq[2] + vq[6]) + w * (vq[7] - vq[5])) - 4.0f * x * (vq[4] + vq[8]),
        2.0f * (x * (vq[1] + vq[3]) + z * (vq[5] + vq[7]) + w * (vq[2] - vq[6])) - 4.0f * y * (vq[0] + vq[8]),
        2.0f * (x * (vq[2] + vq[6]) + y * (vq[5] + vq[7]) + w * (vq[3] - vq[1])) - 4.0f * z * (vq[0] + vq[4])};
    const float radial = dq[0] * w + dq[1] * x + dq[2] * y + dq[3] * z;
    for (int i = 0; i < 4; ++i) grad[3 + i] = (dq[i] - radial * p.q[i]) * p.inv_q_norm;

    for (int k = 0; k < 3; ++k) {
        grad[7 + k] = vm[k] * p.m[k] + vm[3 + k] * p.m[3 + k] + vm[6 + k] * p.m[6 + k];
    }
    grad[10] = v_log * (1.0f - opacity);

    pose[0] = p.c.y * vc.z - p.c.z * vc.y;
    pose[1] = p.c.z * vc.x - p.c.x * vc.z;
    pose[2] = p.c.x * vc.y - p.c.y * vc.x;
    for (int k = 0; k < 3; ++k) {
        pose[0] += p.m[3 + k] * vm[6 + k] - p.m[6 + k] * vm[3 + k];
        pose[1] += p.m[6 + k] * vm[k] - p.m[k] * vm[6 + k];
        pose[2] += p.m[k] * vm[3 + k] - p.m[3 + k] * vm[k];
    }
    pose[3] = vc.x;
    pose[4] = vc.y;
    pose[5] = vc.z;
}

__host__ __device__ inline int sh_count(int degree) { return (degree + 1) * (degree + 1); }

// Real spherical harmonics up to degree 3 in the order and sign used by 3D Gaussian Splatting files.
__device__ inline void sh_basis(int degree, float x, float y, float z, float b[16]) {
    b[0] = 0.28209479177387814f;
    if (degree < 1) return;
    b[1] = -0.48860251190291987f * y;
    b[2] = 0.48860251190291987f * z;
    b[3] = -0.48860251190291987f * x;
    if (degree < 2) return;
    b[4] = 1.0925484305920792f * x * y;
    b[5] = -1.0925484305920792f * y * z;
    b[6] = 0.31539156525252005f * (3.0f * z * z - 1.0f);
    b[7] = -1.0925484305920792f * x * z;
    b[8] = 0.5462742152960396f * (x * x - y * y);
    if (degree < 3) return;
    b[9] = -0.5900435899266435f * y * (3.0f * x * x - y * y);
    b[10] = 2.890611442640554f * x * y * z;
    b[11] = -0.4570457994644658f * y * (5.0f * z * z - 1.0f);
    b[12] = 0.3731763325901154f * z * (5.0f * z * z - 3.0f);
    b[13] = -0.4570457994644658f * x * (5.0f * z * z - 1.0f);
    b[14] = 1.445305721320277f * z * (x * x - y * y);
    b[15] = -0.5900435899266435f * x * (x * x - 3.0f * y * y);
}

__device__ inline void view_direction(const Camera& cam, const float* mean, float d[3]) {
    for (int i = 0; i < 3; ++i) {
        d[i] = mean[i] + cam.r[i] * cam.t[0] + cam.r[3 + i] * cam.t[1] + cam.r[6 + i] * cam.t[2];
    }
    const float inv = 1.0f / fmaxf(sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), 1e-12f);
    for (int i = 0; i < 3; ++i) d[i] *= inv;
}

}  // namespace d2m
