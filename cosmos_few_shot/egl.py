"""Render MuJoCo on the GPU this process computes on.

MuJoCo's EGL backend knows nothing about CUDA_VISIBLE_DEVICES: it takes the first device that accepts a display.  On a
machine with several GPUs that is GPU 0, and if GPU 0 is full the process hangs.  `use_this_gpu` finds the EGL device
of the visible CUDA device.  Call it before the first simulator is created.
"""
from __future__ import annotations

import ctypes
import os
import sys

EGL_CUDA_DEVICE_NV = 0x323A
EGL_EXTENSIONS = 0x3055


def use_this_gpu() -> None:
    """Set MUJOCO_GL and MUJOCO_EGL_DEVICE_ID, unless they are set already."""
    if sys.platform != "linux":       # macOS and Windows have their own renderer, and MuJoCo refuses "egl" there
        return
    if os.environ.setdefault("MUJOCO_GL", "egl") != "egl" or "MUJOCO_EGL_DEVICE_ID" in os.environ:
        return
    try:
        devices = cuda_indices()
    except (OSError, RuntimeError):   # no EGL, or a driver without the device extensions: MuJoCo chooses
        return
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    index = 0                         # the first visible GPU, if EGL counts the visible ones only
    if len([d for d in devices if d is not None]) > len(visible) and "CUDA_VISIBLE_DEVICES" in os.environ:
        index = int(visible[0]) if visible[0].isdigit() else -1        # some drivers count all GPUs
    if devices.count(index) == 1:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(devices.index(index))


def cuda_indices() -> list[int | None]:
    """The CUDA index of every EGL device (None: not an NVIDIA GPU)."""
    egl = ctypes.CDLL("libEGL.so.1")
    egl.eglGetProcAddress.restype, egl.eglGetProcAddress.argtypes = ctypes.c_void_p, [ctypes.c_char_p]

    def function(name: str, result, *arguments):
        address = egl.eglGetProcAddress(name.encode())
        if not address:
            raise RuntimeError(f"libEGL has no {name}")
        return ctypes.CFUNCTYPE(result, *arguments)(address)

    device, integer, attribute = ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t
    query_devices = function("eglQueryDevicesEXT", ctypes.c_uint, integer, ctypes.POINTER(device),
                             ctypes.POINTER(integer))
    query_string = function("eglQueryDeviceStringEXT", ctypes.c_char_p, device, integer)
    query_attribute = function("eglQueryDeviceAttribEXT", ctypes.c_uint, device, integer, ctypes.POINTER(attribute))
    count = integer()
    query_devices(0, None, ctypes.byref(count))
    devices = (device * count.value)()
    query_devices(count.value, devices, ctypes.byref(count))
    indices: list[int | None] = []
    for d in devices:
        index = attribute()
        is_cuda = b"EGL_NV_device_cuda" in (query_string(d, EGL_EXTENSIONS) or b"")
        found = is_cuda and query_attribute(d, EGL_CUDA_DEVICE_NV, ctypes.byref(index))
        indices.append(index.value if found else None)
    return indices
