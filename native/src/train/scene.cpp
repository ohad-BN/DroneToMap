#include "train/scene.h"

#include "render/splat_math.cuh"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace d2m {
namespace {

class Reader {
public:
    explicit Reader(const std::string& path) : in_(path, std::ios::binary), path_(path) {
        if (!in_) throw std::runtime_error("cannot open " + path);
    }
    template <class T>
    void read(T* out, size_t n) {
        in_.read(reinterpret_cast<char*>(out), static_cast<std::streamsize>(n * sizeof(T)));
        if (!in_) throw std::runtime_error("truncated scene file " + path_);
    }
    template <class T>
    T one() {
        T v;
        read(&v, 1);
        return v;
    }
    int count(int limit) {
        const int n = one<int32_t>();
        if (n <= 0 || n > limit) throw std::runtime_error("invalid count in scene file " + path_);
        return n;
    }

private:
    std::ifstream in_;
    std::string path_;
};

}  // namespace

std::string Scene::image_path(const View& view) const {
    char name[64];
    std::snprintf(name, sizeof(name), "/kf%04d_c%d.npy", view.keyframe, view.crop);
    return image_dir + name;
}

Scene load_scene(const std::string& path) {
    Reader in(path);
    char magic[8];
    in.read(magic, 8);
    if (std::memcmp(magic, "D2MSCN01", 8) != 0) throw std::runtime_error(path + " is not a scene file of this version");
    Scene s;
    s.width = in.count(1 << 14);
    s.height = in.count(1 << 14);
    s.fx = in.one<float>();
    s.fy = in.one<float>();
    s.cx = in.one<float>();
    s.cy = in.one<float>();
    s.radius = in.one<float>();
    s.crop_rotation.resize(in.count(1024));
    in.read(s.crop_rotation.data(), s.crop_rotation.size());
    s.crop_masks.resize(s.crop_rotation.size() * s.width * s.height);
    in.read(s.crop_masks.data(), s.crop_masks.size());
    s.lens_w2c.resize(in.count(1 << 20));
    in.read(s.lens_w2c.data(), s.lens_w2c.size());
    s.views.resize(in.count(1 << 24));
    in.read(s.views.data(), s.views.size());
    for (const auto& v : s.views) {
        if (v.crop < 0 || v.crop >= static_cast<int>(s.crop_rotation.size()) || v.lens < 0 ||
            v.lens >= static_cast<int>(s.lens_w2c.size()) || !(v.weight >= 0.0f)) {
            throw std::runtime_error("invalid view in scene file " + path);
        }
    }
    s.camera_centres.resize(3 * static_cast<size_t>(in.count(1 << 20)));
    in.read(s.camera_centres.data(), s.camera_centres.size());
    s.splats = in.count(1 << 26);
    s.geometry.resize(static_cast<size_t>(s.splats) * kGeometry);
    s.colour.resize(static_cast<size_t>(s.splats) * kColour);
    in.read(s.geometry.data(), s.geometry.size());
    in.read(s.colour.data(), s.colour.size());
    s.image_dir.resize(in.count(4096));
    in.read(s.image_dir.data(), s.image_dir.size());
    return s;
}

}  // namespace d2m
