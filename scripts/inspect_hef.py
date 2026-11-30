#!/usr/bin/env python3
"""Raspberry Pi 5 + AI HAT+ 26T (Hailo-8) Environment & YOLO26s-P2 HEF Inspector.

Run directly on your Raspberry Pi 5:
    python3 scripts/inspect_hef.py --hef /path/to/yolo26s_p2.hef

Prints:
1. Python / NumPy ABI check (warns if NumPy >= 2.0 on HailoRT 4.23.0 aarch64)
2. Pi 5 thermal, throttling, PCIe Gen 3 link, Wi-Fi power_save, and GStreamer plugins
3. Exact HEF input/output vstream names, shapes, format types, and quantization info
   so `configs/default_yolo26s_p2.yaml` matches your compiled model 100% verbatim.
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
import numpy as np


def _run_cmd(cmd: list[str]) -> str:
    if shutil.which(cmd[0]) is None:
        return f"[not installed: {cmd[0]}]"
    try:
        return subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=3.0).strip()
    except Exception as exc:
        return f"[error: {exc}]"


def check_system() -> None:
    print("=== 1. System & Runtime Checks ===")
    print(f"Python:   {sys.version.split()[0]} ({platform.machine()})")
    np_ver = np.__version__
    np_warn = "  <-- WARNING: HailoRT 4.23.0 aarch64 requires numpy==1.26.4!" if int(np_ver.split(".")[0]) >= 2 else "  (OK)"
    print(f"NumPy:    {np_ver}{np_warn}")
    print(f"Temp:     {_run_cmd(['vcgencmd', 'measure_temp'])}")
    print(f"Throttle: {_run_cmd(['vcgencmd', 'get_throttled'])}")
    print(f"WiFi PS:  {_run_cmd(['iw', 'dev', 'wlan0', 'get', 'power_save'])}")
    gst_h264 = _run_cmd(["gst-inspect-1.0", "avdec_h264"])
    print(f"GStreamer avdec_h264: {'FOUND' if 'Factory Details' in gst_h264 else 'MISSING'}")

    hailo_pci = _run_cmd(["lspci", "-d", "1e60:", "-vv"])
    for line in hailo_pci.splitlines():
        if any(k in line for k in ("Hailo", "LnkCap:", "LnkSta:")):
            print(f"PCIe:     {line.strip()}")


def inspect_hef(hef_path: str) -> None:
    print(f"\n=== 2. HEF Inspection: {hef_path} ===")
    try:
        from hailo_platform import HEF
    except ImportError as exc:
        print(f"Could not import hailo_platform ({exc}). Run this script on Raspberry Pi 5 with hailo-all installed.")
        return

    hef = HEF(hef_path)
    print("\n-- Input VStreams --")
    for info in hef.get_input_vstream_infos():
        print(
            f"  name={info.name} | shape={info.shape} | format={info.format.type} "
            f"| order={info.format.order} | qp_scale={info.quant_info.qp_scale:.6f} "
            f"| qp_zp={info.quant_info.qp_zp:.4f}"
        )

    print("\n-- Output VStreams --")
    for info in hef.get_output_vstream_infos():
        print(
            f"  name={info.name} | shape={info.shape} | format={info.format.type} "
            f"| order={info.format.order} | qp_scale={info.quant_info.qp_scale:.6f} "
            f"| qp_zp={info.quant_info.qp_zp:.4f}"
        )

    print("\n-- hailortcli parse-hef (summary) --")
    print(_run_cmd(["hailortcli", "parse-hef", hef_path]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Pi 5 + Hailo-8 environment and YOLO26s-P2 HEF.")
    parser.add_argument("--hef", type=str, default="", help="Path to custom YOLO26s-P2 .hef file")
    args = parser.parse_args()
    check_system()
    if args.hef:
        inspect_hef(args.hef)


if __name__ == "__main__":
    main()
