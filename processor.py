import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import numpy as np
except ImportError:
    np = None

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

try:
    import moderngl
except ImportError:
    moderngl = None

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

_SW_RASTER_KEYS = ("llvmpipe", "softpipe", "swiftshader", "microsoft basic", "gdi generic", "chromium")
_CLOUD_CUDA_KEYS = ("tesla", "a100", "v100", "l4", "p100", "h100", "t4")


def _create_integrated_gl_context(cuda_available=False):
    if moderngl is None:
        return None, None
    # Google Colab / cloud GPU containers have no Integrated GPU
    if os.path.exists("/content"):
        return None, None
    ctx = None
    try:
        if sys.platform.startswith("linux"):
            ctx = moderngl.create_standalone_context(backend="egl")
        else:
            ctx = moderngl.create_standalone_context()
        renderer = str(ctx.info.get("GL_RENDERER") or "").strip()
        renderer_l = renderer.lower()
        if not renderer or any(k in renderer_l for k in _SW_RASTER_KEYS):
            ctx.release()
            return None, None
        if cuda_available and any(k in renderer_l for k in _CLOUD_CUDA_KEYS):
            ctx.release()
            return None, None
        return ctx, renderer
    except Exception:
        if ctx is not None:
            try:
                ctx.release()
            except Exception:
                pass
        return None, None


def probe_environment():
    cuda_available = bool(torch is not None and torch.cuda.is_available())
    cuda_name = torch.cuda.get_device_name(0) if cuda_available else None
    cuda_sms = (
        int(torch.cuda.get_device_properties(0).multi_processor_count)
        if cuda_available
        else 0
    )
    gl_ctx, gl_name = _create_integrated_gl_context(cuda_available=cuda_available)
    if gl_ctx is not None:
        try:
            gl_ctx.release()
        except Exception:
            pass
    return {
        "python": sys.executable,
        "cv2": cv2 is not None,
        "cv2Version": cv2.__version__ if cv2 is not None else None,
        "numpy": np is not None,
        "torch": torch is not None,
        "torchVersion": torch.__version__ if torch is not None else None,
        "moderngl": moderngl is not None,
        "cudaAvailable": cuda_available,
        "cudaDeviceName": cuda_name,
        "cudaSms": cuda_sms,
        "integratedGpuAvailable": bool(gl_name),
        "integratedDeviceName": gl_name,
    }


def parse_size(size_str):
    if not size_str or size_str == "original":
        return None
    parts = size_str.lower().split("x")
    if len(parts) != 2:
        return None
    return (int(parts[0]), int(parts[1]))


def _run_opencv_pipeline(bgr, ops, target_wh, gauss_5x5):
    cur = bgr

    if "resize" in ops and target_wh is not None:
        cur = cv2.resize(cur, target_wh, interpolation=cv2.INTER_LINEAR)

    if "grayscale" in ops:
        cur = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)

    if "gaussian" in ops:
        cur_f = cur.astype(np.float32) / 255.0
        cur_f = cv2.filter2D(cur_f, -1, gauss_5x5, borderType=cv2.BORDER_REPLICATE)
        cur = np.clip(cur_f * 255.0, 0, 255).astype(np.uint8)

    if "sobel" in ops:
        gray_u8 = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY) if cur.ndim == 3 else cur
        gray_f = gray_u8.astype(np.float32) / 255.0
        gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
        gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
        mag = np.sqrt(gx * gx + gy * gy + 1e-6)
        cur = np.clip(mag * 255.0, 0, 255).astype(np.uint8)

    return cur


def process_cpu_opencv(img_paths, out_dir, ops, target_wh, parallel=True):
    if cv2 is None or np is None:
        raise RuntimeError("OpenCV (cv2) and NumPy are required for Python CPU mode.")

    # Force strict CPU execution (disable OpenCV OpenCL GPU offload)
    try:
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass

    gauss_5x5 = (
        np.array(
            [
                [1, 4, 6, 4, 1],
                [4, 16, 24, 16, 4],
                [6, 24, 36, 24, 6],
                [4, 16, 24, 16, 4],
                [1, 4, 6, 4, 1],
            ],
            dtype=np.float32,
        )
        / 256.0
    )

    total = len(img_paths)
    total_compute_s = 0.0
    per_image_ms = []

    if not parallel:
        cv2.setNumThreads(1)
        for idx, src_path in enumerate(img_paths):
            bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
            if bgr is None:
                continue

            t0 = time.perf_counter()
            cur = _run_opencv_pipeline(bgr, ops, target_wh, gauss_5x5)
            dt_s = time.perf_counter() - t0
            total_compute_s += dt_s
            per_image_ms.append(round(dt_s * 1000.0, 3))

            cv2.imwrite(str(out_dir / f"{idx:06d}.png"), cur, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if (idx + 1) % 5 == 0 or idx + 1 == total:
                print(json.dumps({"type": "progress", "done": idx + 1, "total": total}), flush=True)

        return (
            total_compute_s * 1000.0,
            f"OpenCV {cv2.__version__} (1-Thread Sequential)",
            per_image_ms,
            {"workers": 1, "batchSize": 1},
        )

    workers = max(2, os.cpu_count() or 4)
    cv2.setNumThreads(1)
    chunk_size = max(workers, 16)
    png_flags = [cv2.IMWRITE_PNG_COMPRESSION, 1]

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, total, chunk_size):
            chunk_paths = img_paths[start : start + chunk_size]
            loaded = []
            for offset, p in enumerate(chunk_paths):
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is not None:
                    loaded.append((start + offset, bgr))

            if not loaded:
                continue

            t0 = time.perf_counter()
            outputs = list(
                pool.map(
                    lambda item: (item[0], _run_opencv_pipeline(item[1], ops, target_wh, gauss_5x5)),
                    loaded,
                )
            )
            dt_s = time.perf_counter() - t0
            total_compute_s += dt_s
            per_item_ms = round((dt_s * 1000.0) / max(1, len(loaded)), 3)
            per_image_ms.extend([per_item_ms] * len(loaded))

            list(pool.map(lambda it: cv2.imwrite(str(out_dir / f"{it[0]:06d}.png"), it[1], png_flags), outputs))

            done_count = min(total, start + len(chunk_paths))
            print(json.dumps({"type": "progress", "done": done_count, "total": total}), flush=True)

    return (
        total_compute_s * 1000.0,
        f"OpenCV {cv2.__version__} ({workers}-Core Parallel)",
        per_image_ms,
        {"workers": workers, "batchSize": chunk_size},
    )


def _run_cuda_batch(rgb_list, target_hw, ops, device, gauss_5x5, sobel_x, sobel_y):
    if target_hw is not None:
        shapes = {(im.shape[0], im.shape[1]) for im in rgb_list}
        if len(shapes) == 1:
            stacked = np.ascontiguousarray(np.stack(rgb_list, axis=0))
            t = torch.from_numpy(stacked).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            batch = F.interpolate(t, size=target_hw, mode="bilinear", align_corners=False)
        else:
            tensors = [
                F.interpolate(
                    torch.from_numpy(im).to(device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float() / 255.0,
                    size=target_hw,
                    mode="bilinear",
                    align_corners=False,
                )
                for im in rgb_list
            ]
            batch = torch.cat(tensors, dim=0)
    else:
        stacked = np.ascontiguousarray(np.stack(rgb_list, axis=0))
        batch = torch.from_numpy(stacked).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0

    cur = batch
    if "grayscale" in ops:
        cur = 0.299 * cur[:, 0:1] + 0.587 * cur[:, 1:2] + 0.114 * cur[:, 2:3]

    if "gaussian" in ops:
        c = cur.shape[1]
        kernel = gauss_5x5.repeat(c, 1, 1, 1)
        cur = F.conv2d(F.pad(cur, (2, 2, 2, 2), mode="replicate"), kernel, groups=c)

    if "sobel" in ops:
        gray = (
            0.299 * cur[:, 0:1] + 0.587 * cur[:, 1:2] + 0.114 * cur[:, 2:3]
            if cur.shape[1] == 3
            else cur
        )
        padded = F.pad(gray, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(padded, sobel_x)
        gy = F.conv2d(padded, sobel_y)
        cur = torch.clamp(torch.sqrt(gx * gx + gy * gy + 1e-6), 0.0, 1.0)

    return (torch.clamp(cur, 0.0, 1.0) * 255.0).byte().cpu().numpy()


def process_gpu_cuda(img_paths, out_dir, ops, target_wh, parallel=True):
    if torch is None or not torch.cuda.is_available():
        raise RuntimeError("No NVIDIA CUDA GPU detected by PyTorch on this system.")
    if cv2 is None or np is None:
        raise RuntimeError("OpenCV (cv2) and NumPy are required.")

    print(
        json.dumps({"type": "status", "message": "Initializing NVIDIA CUDA GPU..."}),
        flush=True,
    )

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    cuda_sms = int(torch.cuda.get_device_properties(0).multi_processor_count)

    gauss_5x5 = (
        torch.tensor(
            [
                [1, 4, 6, 4, 1],
                [4, 16, 24, 16, 4],
                [6, 24, 36, 24, 6],
                [4, 16, 24, 16, 4],
                [1, 4, 6, 4, 1],
            ],
            dtype=torch.float32,
            device=device,
        ).view(1, 1, 5, 5)
        / 256.0
    )
    sobel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=device,
    ).view(1, 1, 3, 3)
    sobel_y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        dtype=torch.float32,
        device=device,
    ).view(1, 1, 3, 3)

    # Full-pipeline CUDA warmup (H2D transfer, interpolation, 3ch/1ch conv2d, sqrt, D2H readback)
    # so image #1 never pays driver/allocator cold-start latency inside the timed loop
    with torch.inference_mode():
        warm_np = [np.zeros((128, 128, 3), dtype=np.uint8)]
        _ = _run_cuda_batch(warm_np, (128, 128), {"resize", "grayscale", "gaussian", "sobel"}, device, gauss_5x5, sobel_x, sobel_y)
        _ = _run_cuda_batch(warm_np, None, {"gaussian", "sobel"}, device, gauss_5x5, sobel_x, sobel_y)
        torch.cuda.synchronize()

    chunk_cap = 16 if parallel else 1
    resize_active = target_wh is not None and "resize" in ops
    target_hw = (target_wh[1], target_wh[0]) if resize_active else None
    total = len(img_paths)
    total_compute_s = 0.0
    per_image_ms = []
    max_batch_used = 1

    print(
        json.dumps({"type": "progress", "done": 0, "total": total}),
        flush=True,
    )

    png_flags = [int(cv2.IMWRITE_PNG_COMPRESSION), 1]
    io_workers = min(4, max(2, os.cpu_count() or 2))

    def _read_rgb(item):
        idx_val, p = item
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        return (idx_val, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def _write_batch(indices, out_u8):
        for b_idx, out_idx in enumerate(indices):
            arr = out_u8[b_idx]
            if arr.shape[0] == 1:
                img_out = arr[0]
            else:
                img_out = cv2.cvtColor(np.transpose(arr, (1, 2, 0)), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_dir / f"{out_idx:06d}.png"), img_out, png_flags)

    with torch.inference_mode(), concurrent.futures.ThreadPoolExecutor(max_workers=io_workers) as io_pool:
        pending_writes = []
        for start in range(0, total, chunk_cap):
            chunk_paths = img_paths[start : start + chunk_cap]
            raw_loaded = list(io_pool.map(_read_rgb, [(start + offset, p) for offset, p in enumerate(chunk_paths)]))
            loaded = [it for it in raw_loaded if it is not None]

            if not loaded:
                done_count = min(total, start + len(chunk_paths))
                print(json.dumps({"type": "progress", "done": done_count, "total": total}), flush=True)
                continue

            # When Resize is active, all frames resize to target_hw and batch cleanly together.
            # On Original resolution, group contiguous frames sharing identical (H, W) into batches.
            sub_batches = []
            if target_hw is not None or not parallel:
                sub_batches = [loaded] if target_hw is not None else [[item] for item in loaded]
            else:
                cur_group = [loaded[0]]
                cur_shape = loaded[0][1].shape[:2]
                for item in loaded[1:]:
                    if item[1].shape[:2] == cur_shape:
                        cur_group.append(item)
                    else:
                        sub_batches.append(cur_group)
                        cur_group = [item]
                        cur_shape = item[1].shape[:2]
                sub_batches.append(cur_group)

            for group in sub_batches:
                valid_indices = [it[0] for it in group]
                rgb_list = [it[1] for it in group]
                if len(rgb_list) > max_batch_used:
                    max_batch_used = len(rgb_list)

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out_u8 = _run_cuda_batch(rgb_list, target_hw, ops, device, gauss_5x5, sobel_x, sobel_y)
                torch.cuda.synchronize()
                dt_s = time.perf_counter() - t0

                total_compute_s += dt_s
                per_item_ms = round((dt_s * 1000.0) / max(1, len(rgb_list)), 3)
                per_image_ms.extend([per_item_ms] * len(rgb_list))

                while len(pending_writes) >= 4:
                    pending_writes.pop(0).result()
                pending_writes.append(io_pool.submit(_write_batch, valid_indices, out_u8))

            done_count = min(total, start + len(chunk_paths))
            print(json.dumps({"type": "progress", "done": done_count, "total": total}), flush=True)

        for fut in pending_writes:
            fut.result()

    mode_label = (
        f"{gpu_name} (Batched ×{max_batch_used})"
        if max_batch_used > 1
        else f"{gpu_name} (1-Image CUDA)"
    )
    return total_compute_s * 1000.0, mode_label, per_image_ms, {"cudaSms": cuda_sms, "batchSize": max_batch_used}


_GL_VERT_SRC = """
#version 330
in vec2 a_pos;
out vec2 v_uv;
void main() {
    v_uv = a_pos * 0.5 + 0.5;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
"""

_GL_RESIZE_FRAG = """
#version 330
uniform sampler2D u_tex;
in vec2 v_uv;
out vec4 outColor;
void main() {
    outColor = vec4(texture(u_tex, v_uv).rgb, 1.0);
}
"""

_GL_GRAYSCALE_FRAG = """
#version 330
uniform sampler2D u_tex;
out vec4 outColor;
void main() {
    vec3 c = texelFetch(u_tex, ivec2(gl_FragCoord.xy), 0).rgb;
    float lum = dot(c, vec3(0.299, 0.587, 0.114));
    outColor = vec4(lum, lum, lum, 1.0);
}
"""

_GL_GAUSSIAN_FRAG = """
#version 330
uniform sampler2D u_tex;
uniform ivec2 u_size;
out vec4 outColor;
const float K[25] = float[25](
    1.0,  4.0,  6.0,  4.0, 1.0,
    4.0, 16.0, 24.0, 16.0, 4.0,
    6.0, 24.0, 36.0, 24.0, 6.0,
    4.0, 16.0, 24.0, 16.0, 4.0,
    1.0,  4.0,  6.0,  4.0, 1.0
);
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec2 maxIdx = u_size - 1;
    vec3 sum = vec3(0.0);
    int idx = 0;
    for (int ky = -2; ky <= 2; ky++) {
        for (int kx = -2; kx <= 2; kx++) {
            ivec2 coord = clamp(p + ivec2(kx, ky), ivec2(0), maxIdx);
            sum += texelFetch(u_tex, coord, 0).rgb * (K[idx++] / 256.0);
        }
    }
    outColor = vec4(sum, 1.0);
}
"""

_GL_SOBEL_FRAG = """
#version 330
uniform sampler2D u_tex;
uniform ivec2 u_size;
out vec4 outColor;
float lumAt(ivec2 coord) {
    vec3 c = texelFetch(u_tex, coord, 0).rgb;
    return dot(c, vec3(0.299, 0.587, 0.114));
}
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec2 maxIdx = u_size - 1;
    float tl = lumAt(clamp(p + ivec2(-1, -1), ivec2(0), maxIdx));
    float tc = lumAt(clamp(p + ivec2( 0, -1), ivec2(0), maxIdx));
    float tr = lumAt(clamp(p + ivec2( 1, -1), ivec2(0), maxIdx));
    float ml = lumAt(clamp(p + ivec2(-1,  0), ivec2(0), maxIdx));
    float mr = lumAt(clamp(p + ivec2( 1,  0), ivec2(0), maxIdx));
    float bl = lumAt(clamp(p + ivec2(-1,  1), ivec2(0), maxIdx));
    float bc = lumAt(clamp(p + ivec2( 0,  1), ivec2(0), maxIdx));
    float br = lumAt(clamp(p + ivec2( 1,  1), ivec2(0), maxIdx));
    float gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
    float gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
    float mag = clamp(sqrt(gx * gx + gy * gy), 0.0, 1.0);
    outColor = vec4(mag, mag, mag, 1.0);
}
"""


def process_gpu_integrated(img_paths, out_dir, ops, target_wh):
    if cv2 is None or np is None:
        raise RuntimeError("OpenCV (cv2) and NumPy are required.")

    cuda_available = bool(torch is not None and torch.cuda.is_available())
    ctx, gpu_name = _create_integrated_gl_context(cuda_available=cuda_available)
    if ctx is None:
        raise RuntimeError("No server Integrated OpenGL GPU detected (headless or software renderer).")

    print(
        json.dumps({"type": "status", "message": f"Initializing Server Integrated GPU ({gpu_name})..."}),
        flush=True,
    )

    try:
        vbo = ctx.buffer(np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype="f4").tobytes())
        progs = {
            "resize": ctx.program(vertex_shader=_GL_VERT_SRC, fragment_shader=_GL_RESIZE_FRAG),
            "grayscale": ctx.program(vertex_shader=_GL_VERT_SRC, fragment_shader=_GL_GRAYSCALE_FRAG),
            "gaussian": ctx.program(vertex_shader=_GL_VERT_SRC, fragment_shader=_GL_GAUSSIAN_FRAG),
            "sobel": ctx.program(vertex_shader=_GL_VERT_SRC, fragment_shader=_GL_SOBEL_FRAG),
        }
        vaos = {name: ctx.simple_vertex_array(prog, vbo, "a_pos") for name, prog in progs.items()}

        src_cache = {"size": (0, 0), "tex": None}
        fbo_cache = {"size": (0, 0), "ping": None, "pong": None}

        def _make_target(w, h):
            tex = ctx.texture((w, h), 4)
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
            fbo = ctx.framebuffer(color_attachments=[tex])
            return {"tex": tex, "fbo": fbo}

        def _ensure_src(w, h):
            if src_cache["size"] == (w, h) and src_cache["tex"] is not None:
                return src_cache["tex"]
            if src_cache["tex"] is not None:
                src_cache["tex"].release()
            tex = ctx.texture((w, h), 3)
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
            src_cache["tex"] = tex
            src_cache["size"] = (w, h)
            return tex

        def _ensure_targets(w, h):
            if fbo_cache["size"] == (w, h) and fbo_cache["ping"] is not None:
                return fbo_cache["ping"], fbo_cache["pong"]
            for key in ("ping", "pong"):
                if fbo_cache[key] is not None:
                    fbo_cache[key]["fbo"].release()
                    fbo_cache[key]["tex"].release()
            fbo_cache["ping"] = _make_target(w, h)
            fbo_cache["pong"] = _make_target(w, h)
            fbo_cache["size"] = (w, h)
            return fbo_cache["ping"], fbo_cache["pong"]

        def _draw(name, in_tex, dst_fbo, w, h):
            prog = progs[name]
            dst_fbo.use()
            ctx.viewport = (0, 0, w, h)
            in_tex.use(0)
            prog["u_tex"].value = 0
            if "u_size" in prog:
                prog["u_size"].value = (w, h)
            vaos[name].render(moderngl.TRIANGLE_STRIP)

        # Warm up GL shaders & FBO pipeline before timed loop
        warm_tex = _ensure_src(128, 128)
        warm_tex.write(np.zeros((128, 128, 3), dtype=np.uint8).tobytes(), alignment=1)
        p_a, p_b = _ensure_targets(128, 128)
        _draw("resize", warm_tex, p_a["fbo"], 128, 128)
        _draw("grayscale", p_a["tex"], p_b["fbo"], 128, 128)
        _draw("gaussian", p_b["tex"], p_a["fbo"], 128, 128)
        _draw("sobel", p_a["tex"], p_b["fbo"], 128, 128)
        ctx.finish()

        total = len(img_paths)
        total_compute_s = 0.0
        per_image_ms = []
        chunk_cap = 16
        png_flags = [int(cv2.IMWRITE_PNG_COMPRESSION), 1]
        io_workers = min(4, max(2, os.cpu_count() or 2))

        def _read_rgb(item):
            idx_val, p = item
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                return None
            return (idx_val, np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

        def _write_outputs(items):
            for out_idx, rgb_out in items:
                cv2.imwrite(str(out_dir / f"{out_idx:06d}.png"), cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR), png_flags)

        print(json.dumps({"type": "progress", "done": 0, "total": total}), flush=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=io_workers) as io_pool:
            pending_writes = []
            for start in range(0, total, chunk_cap):
                chunk_paths = img_paths[start : start + chunk_cap]
                raw_loaded = list(io_pool.map(_read_rgb, [(start + offset, p) for offset, p in enumerate(chunk_paths)]))
                loaded = [it for it in raw_loaded if it is not None]

                chunk_out = []
                for out_idx, rgb in loaded:
                    src_h, src_w = rgb.shape[:2]
                    if target_wh is not None and "resize" in ops:
                        dst_w, dst_h = target_wh
                    else:
                        dst_w, dst_h = src_w, src_h

                    ctx.finish()
                    t0 = time.perf_counter()
                    src_tex = _ensure_src(src_w, src_h)
                    ping, pong = _ensure_targets(dst_w, dst_h)
                    src_tex.write(rgb.tobytes(), alignment=1)

                    _draw("resize", src_tex, ping["fbo"], dst_w, dst_h)
                    active_read, next_write = ping, pong
                    if "grayscale" in ops:
                        _draw("grayscale", active_read["tex"], next_write["fbo"], dst_w, dst_h)
                        active_read, next_write = next_write, active_read
                    if "gaussian" in ops:
                        _draw("gaussian", active_read["tex"], next_write["fbo"], dst_w, dst_h)
                        active_read, next_write = next_write, active_read
                    if "sobel" in ops:
                        _draw("sobel", active_read["tex"], next_write["fbo"], dst_w, dst_h)
                        active_read, next_write = next_write, active_read

                    ctx.finish()
                    raw_out = active_read["fbo"].read(components=3, alignment=1)
                    dt_s = time.perf_counter() - t0

                    total_compute_s += dt_s
                    per_image_ms.append(round(dt_s * 1000.0, 3))
                    out_arr = np.frombuffer(raw_out, dtype=np.uint8).reshape(dst_h, dst_w, 3)
                    chunk_out.append((out_idx, out_arr))

                if chunk_out:
                    while len(pending_writes) >= 4:
                        pending_writes.pop(0).result()
                    pending_writes.append(io_pool.submit(_write_outputs, chunk_out))

                done_count = min(total, start + len(chunk_paths))
                print(json.dumps({"type": "progress", "done": done_count, "total": total}), flush=True)

            for fut in pending_writes:
                fut.result()

        return total_compute_s * 1000.0, f"{gpu_name} (Server OpenGL GPU)", per_image_ms, {"batchSize": 1}
    finally:
        try:
            ctx.release()
        except Exception:
            pass


def compute_series_stats(values):
    if not values:
        return None
    arr = sorted(float(v) for v in values)
    n = len(arr)
    mean = sum(arr) / n
    var = sum((x - mean) ** 2 for x in arr) / n
    mid = arr[n // 2] if n % 2 == 1 else (arr[n // 2 - 1] + arr[n // 2]) / 2.0
    p95_idx = min(n - 1, int(0.95 * (n - 1)))
    return {
        "minMs": round(arr[0], 3),
        "maxMs": round(arr[-1], 3),
        "avgMs": round(mean, 3),
        "medianMs": round(mid, 3),
        "p95Ms": round(arr[p95_idx], 3),
        "stdDevMs": round(var ** 0.5, 3),
    }


def downsample_series(values, max_points=240):
    if not values:
        return []
    n = len(values)
    if n <= max_points:
        return [round(float(v), 3) for v in values]
    return [
        round(float(values[min(n - 1, round(i * (n - 1) / (max_points - 1)))]), 3)
        for i in range(max_points)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--input-dir", type=str)
    parser.add_argument("--output-dir", type=str)
    parser.add_argument("--mode", choices=["cpu", "cuda", "integrated", "gpu"], default="cpu")
    parser.add_argument("--ops", type=str, default="resize,grayscale,gaussian,sobel")
    parser.add_argument("--size", type=str, default="1920x1080")
    parser.add_argument("--parallel", type=int, choices=[0, 1], default=1)
    args = parser.parse_args()

    if args.probe:
        print(json.dumps(probe_environment()))
        return

    if not args.input_dir or not args.output_dir:
        print(json.dumps({"type": "error", "error": "Missing --input-dir or --output-dir"}), flush=True)
        sys.exit(1)

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_paths = sorted(
        [p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS]
    )
    if not img_paths:
        print(json.dumps({"type": "error", "error": "No valid image files found."}), flush=True)
        sys.exit(1)

    ops = {op.strip() for op in args.ops.split(",") if op.strip()}
    target_wh = parse_size(args.size)
    is_parallel = args.parallel == 1

    try:
        t_wall0 = time.perf_counter()
        if args.mode in ("gpu", "cuda"):
            total_ms, device_name, per_image_ms, exec_meta = process_gpu_cuda(
                img_paths, out_dir, ops, target_wh, parallel=is_parallel
            )
        elif args.mode == "integrated":
            total_ms, device_name, per_image_ms, exec_meta = process_gpu_integrated(
                img_paths, out_dir, ops, target_wh
            )
        else:
            total_ms, device_name, per_image_ms, exec_meta = process_cpu_opencv(
                img_paths, out_dir, ops, target_wh, parallel=is_parallel
            )
        wall_ms = (time.perf_counter() - t_wall0) * 1000.0

        print(
            json.dumps(
                {
                    "type": "done",
                    "count": len(img_paths),
                    "totalMs": round(total_ms, 3),
                    "wallMs": round(wall_ms, 3),
                    "deviceName": device_name,
                    "execMeta": exec_meta,
                    "stats": compute_series_stats(per_image_ms),
                    "perImageMs": downsample_series(per_image_ms),
                }
            ),
            flush=True,
        )
    except Exception as exc:
        print(json.dumps({"type": "error", "error": str(exc)}), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
