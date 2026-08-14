"""
tools/check_opencl.py
=====================
Prints everything about the OpenCL setup on whatever machine you run it on.

Use it when:
  - the app says "NumPy CPU fallback" and you expected the GPU,
  - you have just deployed the container and want to prove OpenCL is real,
  - you are about to demo and want to know which device you will be using.

Run it like this:
    python tools/check_opencl.py
"""

import os
import sys

THIS_FOLDER = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_FOLDER)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import parameters


def print_heading(text):
    print("")
    print("=" * 68)
    print(text)
    print("=" * 68)


def check_the_sdk_paths():
    """Are the SDK folders from parameters.py actually there?"""
    print_heading("1. OpenCL SDK paths (from parameters.py)")

    parameters.export_opencl_environment_variables()

    things_to_check = [
        ("SDK root", parameters.OPENCL_SDK_ROOT),
        ("Include dir", parameters.OPENCL_INCLUDE_DIR),
        ("Library dir (x64)", parameters.OPENCL_LIB_DIR_X64),
        ("Library dir (Win32)", parameters.OPENCL_LIB_DIR_WIN32),
    ]

    for label, path in things_to_check:
        if os.path.isdir(path):
            contents = os.listdir(path)
            note = str(len(contents)) + " entries"
            if len(contents) == 0:
                note = note + "  <- EMPTY"
            print("  [ok]      " + label + ": " + path + "  (" + note + ")")
        else:
            print("  [missing] " + label + ": " + path)

    print("")
    print("  Note: the Python engine does NOT need these folders. It loads the")
    print("  ICD loader at run time instead. They are here for C/C++ builds.")


def check_the_runtime_loader():
    """Is the ICD loader - the thing PyOpenCL actually opens - present?"""
    print_heading("2. OpenCL runtime (the ICD loader)")

    if sys.platform.startswith("win"):
        path = parameters.OPENCL_RUNTIME_DLL_WINDOWS
    else:
        path = parameters.OPENCL_RUNTIME_SO_LINUX

    if os.path.isfile(path):
        print("  [ok]      " + path)
    else:
        print("  [missing] " + path)
        print("            Without this, no OpenCL device can be opened at all.")


def check_the_devices():
    """List every platform and device the driver will admit to having."""
    print_heading("3. Platforms and devices")

    try:
        import pyopencl
    except ImportError as problem:
        print("  PyOpenCL is not installed: " + str(problem))
        print("  Fix it with:  pip install pyopencl")
        return None

    platforms = pyopencl.get_platforms()
    if len(platforms) == 0:
        print("  No OpenCL platforms found.")
        return None

    found_any = False
    for platform in platforms:
        print("")
        print("  Platform: " + platform.name.strip())
        print("    vendor  : " + platform.vendor.strip())
        print("    version : " + platform.version.strip())

        devices = platform.get_devices()
        if len(devices) == 0:
            print("    (no devices on this platform)")
            continue

        for device in devices:
            found_any = True
            kind = pyopencl.device_type.to_string(device.type)
            memory_in_mb = device.global_mem_size // (1024 * 1024)
            print("")
            print("    Device: " + device.name.strip())
            print("      type            : " + kind)
            print("      compute units   : " + str(device.max_compute_units))
            print("      max work group  : " + str(device.max_work_group_size))
            print("      global memory   : " + str(memory_in_mb) + " MB")
            print("      driver version  : " + device.driver_version.strip())

    if not found_any:
        return None
    return pyopencl


def check_the_engine_starts():
    """Actually build the engine and score a position."""
    print_heading("4. Engine start-up test")

    import opencl_engine

    engine, message = opencl_engine.build_engine()
    print("  " + message)
    print("  Backend : " + engine.backend_name)
    print("  Device  : " + engine.describe_device())
    print("  Network : " + engine.describe_network())

    score = engine.evaluate_fen(parameters.CHESS_START_FEN)
    print("")
    print("  Starting position score : " + str(round(score, 4)) + " centipawns")
    if abs(score) < 0.001:
        print("  [ok] Symmetric position scores zero, as it should.")
    else:
        print("  [warning] Expected about 0.0 for the starting position.")

    return engine


def check_the_preference_was_honoured(engine):
    """Did we get the kind of device parameters.py asked for?"""
    print_heading("5. Summary")

    wanted = parameters.OPENCL_PREFERRED_DEVICE_TYPE
    print("  Preferred device type (parameters.py) : " + wanted)
    print("  Actually running on                   : " + engine.backend_name)

    if engine.backend_name == "OpenCL":
        print("")
        print("  OpenCL is working. The kernels in kernels/evaluate.cl are being")
        print("  compiled by the driver and executed on the device above.")
    else:
        print("")
        print("  Running on the NumPy fallback, not OpenCL.")
        print("  Results will still be correct, just slower on large batches.")
        print("  Look at sections 2 and 3 above to find out why.")


def run():
    print("OpenCL environment check for: " + parameters.APP_TITLE)
    print("Python " + sys.version.split(" ")[0] + " on " + sys.platform)

    check_the_sdk_paths()
    check_the_runtime_loader()
    check_the_devices()
    engine = check_the_engine_starts()
    check_the_preference_was_honoured(engine)
    print("")


if __name__ == "__main__":
    run()
