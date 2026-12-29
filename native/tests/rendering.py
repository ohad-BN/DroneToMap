"""ctypes access to the native renderer, plus gsplat as the reference implementation."""
from __future__ import annotations

import ctypes

import torch


class Camera(ctypes.Structure):
    _fields_ = [
        ("r", ctypes.c_float * 9), ("t", ctypes.c_float * 3),
        ("fx", ctypes.c_float), ("fy", ctypes.c_float), ("cx", ctypes.c_float), ("cy", ctypes.c_float),
        ("width", ctypes.c_int32), ("height", ctypes.c_int32), ("near_z", ctypes.c_float), ("far_z", ctypes.c_float),
    ]


class Stats(ctypes.Structure):
    _fields_ = [("visible", ctypes.c_int64), ("intersections", ctypes.c_int64), ("memory_bytes", ctypes.c_uint64)]


def camera(viewmat: torch.Tensor, k: torch.Tensor, width: int, height: int) -> Camera:
    """*k* counts pixel i as centred at i + 0.5, like gsplat."""
    v, k = viewmat.cpu().double(), k.cpu().double()
    return Camera(
        (ctypes.c_float * 9)(*v[:3, :3].flatten().tolist()), (ctypes.c_float * 3)(*v[:3, 3].tolist()),
        float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]), width, height, 0.1, 1000.0,
    )


class Renderer:
    def __init__(self, native) -> None:
        self.native, lib = native, native.lib
        ptr, i32 = ctypes.c_void_p, ctypes.c_int32
        lib.d2m_renderer_create.argtypes = [ctypes.POINTER(ptr)]
        lib.d2m_renderer_destroy.argtypes = [ptr]
        lib.d2m_render.argtypes = [ptr, ptr, ptr, i32, ptr, i32, ptr, ptr, ptr]
        lib.d2m_render_backward.argtypes = [ptr, ptr, ptr, i32, ptr, i32] + [ptr] * 8
        lib.d2m_renderer_stats.argtypes = [ptr, ptr]
        self.handle = ptr()
        self._check(lib.d2m_renderer_create(ctypes.byref(self.handle)))

    def _check(self, rc: int) -> None:
        if rc != 0:
            raise RuntimeError(self.native.lib.d2m_last_error().decode())

    def close(self) -> None:
        self.native.lib.d2m_renderer_destroy(self.handle)
        self.handle = None

    def render(self, geometry, colour, cam: Camera, sh_degree: int, active_tiles=None):
        rgb = torch.empty((cam.height, cam.width, 3), device="cuda")
        alpha = torch.empty((cam.height, cam.width), device="cuda")
        self._check(self.native.lib.d2m_render(
            self.handle, geometry.data_ptr(), colour.data_ptr(), len(geometry), ctypes.byref(cam), sh_degree,
            None if active_tiles is None else active_tiles.data_ptr(), rgb.data_ptr(), alpha.data_ptr()))
        return rgb, alpha

    def backward(self, geometry, colour, cam: Camera, sh_degree: int, rgb, alpha, d_rgb, d_alpha=None, error=None):
        dg, dc, dp = torch.empty_like(geometry), torch.empty_like(colour), torch.empty(6, device="cuda")
        self._check(self.native.lib.d2m_render_backward(
            self.handle, geometry.data_ptr(), colour.data_ptr(), len(geometry), ctypes.byref(cam), sh_degree,
            rgb.data_ptr(), alpha.data_ptr(), d_rgb.data_ptr(), None if d_alpha is None else d_alpha.data_ptr(),
            None if error is None else error.data_ptr(), dg.data_ptr(), dc.data_ptr(), dp.data_ptr()))
        return dg, dc, dp

    def stats(self) -> Stats:
        out = Stats()
        self._check(self.native.lib.d2m_renderer_stats(self.handle, ctypes.byref(out)))
        return out


def gsplat_render(geometry, colour, viewmat, k, width, height, sh_degree):
    """The same picture through gsplat. View directions are constants, as in the native renderer."""
    import gsplat
    from gsplat.cuda._wrapper import spherical_harmonics

    means = geometry[:, :3]
    centre = -viewmat[:3, :3].T @ viewmat[:3, 3]
    n = (sh_degree + 1) ** 2
    rgb = spherical_harmonics(sh_degree, (means - centre).detach(), colour.reshape(-1, 16, 3)[:, :n]) + 0.5
    image, alpha, _ = gsplat.rasterization(
        means, torch.nn.functional.normalize(geometry[:, 3:7], dim=-1),
        torch.exp(geometry[:, 7:10].clamp(-12, 4)), torch.sigmoid(geometry[:, 10]), rgb.clamp_min(0),
        viewmat[None], k[None], width, height, near_plane=0.1, far_plane=1000.0,
        rasterize_mode="antialiased", packed=True)
    return image[0], alpha[0, ..., 0]
