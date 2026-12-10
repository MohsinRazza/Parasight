import argparse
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
    numpy = None
    np = None

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def probe_environment():
    cuda_available = bool(torch is not None and torch.cuda.is_available())
    cuda_name = torch.cuda.get_device_name(0) if cuda_available else None
    cuda_sms = (
        int(torch.cuda.get_device_properties(0).multi_processor_count)
        if cuda_available
        else 0
    )
    return {
        "python": sys.executable,
        "cv2": cv2 is not None,
        "cv2Version": cv2.__version__ if cv2 is not None else None,
        "numpy": np is not None,
        "torch": torch is not None,
        "torchVersion": torch.__version__ if torch is not None else None,
        "cudaAvailable": cuda_available,
        "cudaDeviceName": cuda_name,
        "cudaSms": cuda_sms,
    }


def parse_size(size_str):
    if not size_str or size_str == "original":
        return None
    parts = size_str.lower().split("x")
    if len(parts) != 2:
        return None
    return (int(parts[0]), int(parts[1]))  # (width, height)


def process_cpu_opencv(img_paths, out_dir, ops, target_wh):
    if cv2 is None or np is None:
        raise RuntimeError("OpenCV (cv2) and NumPy are required for Python CPU mode.")

    # True sequential baseline
    cv2.setNumThreads(1)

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

    for idx, src_path in enumerate(img_paths):
        bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue

        t0 = time.perf_counter()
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

        total_compute_s += time.perf_counter() - t0

        out_path = out_dir / f"{idx:06d}.png"
        cv2.imwrite(str(out_path), cur)

        if (idx + 1) % 5 == 0 or idx + 1 == total:
            print(json.dumps({"type": "progress", "done": idx + 1, "total": total}), flush=True)

    return total_compute_s * 1000.0, f"OpenCV {cv2.__version__} (CPU Sequential)"


def process_gpu_cuda(img_paths, out_dir, ops, target_wh):
    if torch is None or not torch.cuda.is_available():
        raise RuntimeError("No NVIDIA CUDA GPU detected by PyTorch on this system.")
    if cv2 is None or np is None:
        raise RuntimeError("OpenCV (cv2) and NumPy are required.")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)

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

    # Warmup CUDA kernels so initialization does not skew measurement
    dummy = torch.zeros((1, 3, 64, 64), dtype=torch.float32, device=device)
    _ = F.conv2d(dummy[:, 0:1], gauss_5x5, padding=2)
    torch.cuda.synchronize()

    # Batch size of 4 keeps VRAM safe on 2GB GPUs while saturating CUDA cores
    batch_size = 4 if target_wh is not None else 1
    total = len(img_paths)
    total_compute_s = 0.0

    for start in range(0, total, batch_size):
        chunk_paths = img_paths[start : start + batch_size]
        rgb_list = []
        valid_indices = []

        for offset, p in enumerate(chunk_paths):
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is not None:
                rgb_list.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                valid_indices.append(start + offset)

        if not rgb_list:
            continue

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        if target_wh is not None and "resize" in ops:
            target_hw = (target_wh[1], target_wh[0])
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
            # Original sizes may differ, process single tensor
            batch = torch.from_numpy(rgb_list[0]).to(device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float() / 255.0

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

        out_u8 = (torch.clamp(cur, 0.0, 1.0) * 255.0).byte().cpu().numpy()
        torch.cuda.synchronize()
        total_compute_s += time.perf_counter() - t0

        for b_idx, out_idx in enumerate(valid_indices):
            arr = out_u8[b_idx]
            if arr.shape[0] == 1:
                img_out = arr[0]
            else:
                img_out = cv2.cvtColor(np.transpose(arr, (1, 2, 0)), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_dir / f"{out_idx:06d}.png"), img_out)

        done_count = min(total, start + len(chunk_paths))
        print(json.dumps({"type": "progress", "done": done_count, "total": total}), flush=True)

    return total_compute_s * 1000.0, gpu_name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--input-dir", type=str)
    parser.add_argument("--output-dir", type=str)
    parser.add_argument("--mode", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--ops", type=str, default="resize,grayscale,gaussian,sobel")
    parser.add_argument("--size", type=str, default="1920x1080")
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

    try:
        if args.mode == "gpu":
            total_ms, device_name = process_gpu_cuda(img_paths, out_dir, ops, target_wh)
        else:
            total_ms, device_name = process_cpu_opencv(img_paths, out_dir, ops, target_wh)

        print(
            json.dumps(
                {
                    "type": "done",
                    "count": len(img_paths),
                    "totalMs": round(total_ms, 3),
                    "deviceName": device_name,
                }
            ),
            flush=True,
        )
    except Exception as exc:
        print(json.dumps({"type": "error", "error": str(exc)}), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
