#include <torch/extension.h>
#include <tuple>

torch::Tensor fused_sky_bilagrid_forward_cuda(
    const torch::Tensor& pred_rgb,
    const torch::Tensor& alpha,
    const torch::Tensor& rays_cam,
    const torch::Tensor& R_w2c,
    const torch::Tensor& sky_faces,
    const torch::Tensor& bilagrid,
    bool use_bilagrid,
    bool horizon_mask,
    float horizon_low_z,
    float horizon_high_z);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
fused_sky_bilagrid_backward_cuda(
    const torch::Tensor& grad_out,
    const torch::Tensor& pred_rgb,
    const torch::Tensor& alpha,
    const torch::Tensor& rays_cam,
    const torch::Tensor& R_w2c,
    const torch::Tensor& sky_faces,
    const torch::Tensor& bilagrid,
    bool use_bilagrid,
    bool horizon_mask,
    float horizon_low_z,
    float horizon_high_z);

void masked_adam_step_cuda(
    torch::Tensor& param,
    const torch::Tensor& grad,
    torch::Tensor& exp_avg,
    torch::Tensor& exp_avg_sq,
    const torch::Tensor& vis_mask,
    float lr,
    float beta1,
    float beta2,
    float eps,
    int64_t step_t);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
fused_ssim_forward_cuda(const torch::Tensor& img1, const torch::Tensor& img2);

torch::Tensor fused_ssim_backward_cuda(
    const torch::Tensor& grad_out,
    const torch::Tensor& img1,
    const torch::Tensor& img2,
    const torch::Tensor& dm_dmu1,
    const torch::Tensor& dm_dsigma1_sq,
    const torch::Tensor& dm_dsigma12);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_sky_bilagrid_forward", &fused_sky_bilagrid_forward_cuda,
          "Fused skybox + alpha composite + optional 3D bilagrid forward (CUDA)");
    m.def("fused_sky_bilagrid_backward", &fused_sky_bilagrid_backward_cuda,
          "Fused skybox + alpha composite + optional 3D bilagrid backward (CUDA)");
    m.def("masked_adam_step", &masked_adam_step_cuda,
          "Visibility-masked Adam step compatible with MCMCStrategy (CUDA)");
    m.def("fused_ssim_forward", &fused_ssim_forward_cuda,
          "Fused 11x11 Gaussian SSIM forward (CUDA)");
    m.def("fused_ssim_backward", &fused_ssim_backward_cuda,
          "Fused 11x11 Gaussian SSIM backward (CUDA)");
}
