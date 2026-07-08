from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path


def library_name() -> str:
    if sys.platform == "win32":
        return "c_bindings.dll"
    if sys.platform == "darwin":
        return "libc_bindings.dylib"
    return "libc_bindings.so"


def load_library() -> ctypes.CDLL:
    library_path = Path(__file__).with_name("build") / library_name()
    if sys.platform == "win32":
        os.add_dll_directory(str(library_path.parent))
    return ctypes.CDLL(str(library_path))


def main() -> int:
    bindings = load_library()

    bindings.example_version.restype = ctypes.c_char_p
    bindings.example_add.argtypes = [ctypes.c_int, ctypes.c_int]
    bindings.example_add.restype = ctypes.c_int
    bindings.example_sum_array.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_size_t, ctypes.POINTER(ctypes.c_int)]
    bindings.example_sum_array.restype = ctypes.c_int
    bindings.example_calculator_create.argtypes = [ctypes.c_int]
    bindings.example_calculator_create.restype = ctypes.c_void_p
    bindings.example_calculator_add.argtypes = [ctypes.c_void_p, ctypes.c_int]
    bindings.example_calculator_add.restype = ctypes.c_int
    bindings.example_calculator_destroy.argtypes = [ctypes.c_void_p]

    values = (ctypes.c_int * 4)(10, 20, 30, 40)
    total = ctypes.c_int()

    print(f"version: {bindings.example_version().decode('utf-8')}")
    print(f"add: {bindings.example_add(7, 8)}")

    if bindings.example_sum_array(values, len(values), ctypes.byref(total)) == 0:
        print(f"sum: {total.value}")

    calculator = bindings.example_calculator_create(50)
    if not calculator:
        return 1

    try:
        print(f"calculator: {bindings.example_calculator_add(calculator, 12)}")
    finally:
        bindings.example_calculator_destroy(calculator)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
