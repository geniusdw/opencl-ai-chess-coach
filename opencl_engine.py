"""
opencl_engine.py
================
The deep-learning board evaluator, accelerated with OpenCL.

WHY PYTHON + PyOpenCL AND NOT C++
---------------------------------
Two practical reasons, both checked on this machine:

1. E:\\OpenCL\\lib\\x64 is empty - only the 32-bit OpenCL.lib is present.
   A 64-bit C++ build would fail to link without first rebuilding an x64
   import library. PyOpenCL does not link against a .lib at all: it loads the
   ICD loader (C:\\Windows\\System32\\OpenCL.dll) at run time, so it works
   with the SDK exactly as it is installed.

2. One language for the whole stack means the Docker image needs no compiler
   and no build step, which is what makes the free hosted demo practical.

The OpenCL C kernels still live in a real .cl file (kernels/evaluate.cl) and
are compiled by the GPU driver at start-up, so this is genuine OpenCL work -
Python is only the host program that feeds the device.

WHAT THIS FILE CONTAINS
-----------------------
    OpenCLEngine   - runs the network on the GPU (or any OpenCL device)
    NumpyEngine    - the same maths in plain NumPy, used if no device exists
    build_engine() - picks one of the two and hands it back ready to use
"""

import os

import numpy as np

import parameters
import board_encoder


# PyOpenCL is imported lazily inside OpenCLEngine.start() so that the rest of
# the project still imports cleanly on a machine with no OpenCL at all.


class EngineWeights:
    """Loads the weight file and holds the six arrays. Nothing clever."""

    def __init__(self):
        self.w1 = None
        self.b1 = None
        self.w2 = None
        self.b2 = None
        self.w3 = None
        self.b3 = None
        self.loaded = False

    def load_from_disk(self):
        """Read weights/eval_weights.npz. Raises if the file is missing."""
        if not os.path.isfile(parameters.WEIGHTS_FILE):
            raise FileNotFoundError(
                "Weight file not found: "
                + parameters.WEIGHTS_FILE
                + "\nRun this first:  python tools/build_weights.py"
            )

        data = np.load(parameters.WEIGHTS_FILE)
        self.w1 = np.ascontiguousarray(data["w1"], dtype=np.float32)
        self.b1 = np.ascontiguousarray(data["b1"], dtype=np.float32)
        self.w2 = np.ascontiguousarray(data["w2"], dtype=np.float32)
        self.b2 = np.ascontiguousarray(data["b2"], dtype=np.float32)
        self.w3 = np.ascontiguousarray(data["w3"], dtype=np.float32)
        self.b3 = np.ascontiguousarray(data["b3"], dtype=np.float32)
        self.loaded = True

    def describe_shapes(self):
        text = (
            "layer1 " + str(self.w1.shape)
            + "  layer2 " + str(self.w2.shape)
            + "  layer3 " + str(self.w3.shape)
        )
        return text


class OpenCLEngine:
    """
    Runs the evaluation network on an OpenCL device.

    Typical use:
        engine = OpenCLEngine()
        engine.start()
        score = engine.evaluate_fen(some_fen)
        scores = engine.evaluate_many_fens([fen1, fen2, fen3])
    """

    def __init__(self):
        self.encoder = board_encoder.BoardEncoder()
        self.weights = EngineWeights()

        # These are filled in by start().
        self.opencl_module = None
        self.context = None
        self.queue = None
        self.program = None
        self.device = None
        self.device_buffers = {}
        self.kernels = {}

        self.is_running = False
        self.backend_name = "OpenCL"
        self.last_error_message = ""

    # -- start-up ---------------------------------------------------------

    def start(self):
        """
        Set everything up: find a device, compile the kernels, upload the
        weights. Returns True if it worked, False if it did not.
        """
        parameters.export_opencl_environment_variables()

        try:
            import pyopencl
        except ImportError as problem:
            self.last_error_message = "PyOpenCL is not installed: " + str(problem)
            return False

        self.opencl_module = pyopencl

        try:
            self.weights.load_from_disk()
            self.device = self.choose_a_device()
            if self.device is None:
                self.last_error_message = "No OpenCL device was found on this machine."
                return False

            self.context = pyopencl.Context(devices=[self.device])
            self.queue = pyopencl.CommandQueue(self.context)
            self.program = self.compile_the_kernels()
            self.grab_the_kernels_once()
            self.upload_the_weights()
        except Exception as problem:
            self.last_error_message = str(problem)
            return False

        self.is_running = True
        return True

    def choose_a_device(self):
        """
        Look at every OpenCL platform on the machine and pick the best device.

        WHY THIS IS NOT JUST "TAKE THE FIRST ONE"
        -----------------------------------------
        A Windows machine often reports the same physical GPU twice: once
        through the real vendor driver and once through Microsoft's OpenCLOn12
        compatibility layer. On this development machine that looks like:

            Intel(R) OpenCL Graphics  -> Iris Xe, 80 compute units   <- the real one
            OpenCLOn12                -> Iris Xe,  1 compute unit    <- the wrapper

        Both say "GPU". Taking whichever comes back first would be a coin flip
        between an 80-unit device and a 1-unit device. So among the devices of
        the type we want, we take the one with the most compute units.
        """
        pyopencl = self.opencl_module
        wanted = parameters.OPENCL_PREFERRED_DEVICE_TYPE.upper()

        all_devices = []
        for platform in pyopencl.get_platforms():
            for device in platform.get_devices():
                all_devices.append(device)

        if len(all_devices) == 0:
            return None

        # Keep only the devices whose type we asked for.
        matching_devices = []
        for device in all_devices:
            if wanted == "GPU" and device.type & pyopencl.device_type.GPU:
                matching_devices.append(device)
            elif wanted == "CPU" and device.type & pyopencl.device_type.CPU:
                matching_devices.append(device)
            elif wanted == "ANY":
                matching_devices.append(device)

        # Nothing of that type? Then anything is better than nothing.
        if len(matching_devices) == 0:
            matching_devices = all_devices

        # Take the widest device we found.
        best_device = matching_devices[0]
        for device in matching_devices:
            if device.max_compute_units > best_device.max_compute_units:
                best_device = device

        return best_device

    def compile_the_kernels(self):
        """Read kernels/evaluate.cl and hand it to the OpenCL driver."""
        pyopencl = self.opencl_module

        kernel_file = open(parameters.OPENCL_KERNEL_FILE, "r", encoding="utf-8")
        kernel_source = kernel_file.read()
        kernel_file.close()

        program = pyopencl.Program(self.context, kernel_source).build()

        if parameters.OPENCL_SHOW_BUILD_LOG:
            print(program.get_build_info(self.device, pyopencl.program_build_info.LOG))

        return program

    def grab_the_kernels_once(self):
        """
        Fetch each kernel object one time and keep it.

        Writing self.program.dense_relu creates a BRAND NEW kernel object every
        time you touch it, which is slow and makes PyOpenCL print a warning.
        We look each one up once here and reuse the objects for the whole run.
        """
        pyopencl = self.opencl_module
        for kernel_name in ["dense_relu", "dense_linear", "squash_to_centipawns"]:
            self.kernels[kernel_name] = pyopencl.Kernel(self.program, kernel_name)

    def upload_the_weights(self):
        """Copy the six weight arrays onto the device once, at start-up."""
        pyopencl = self.opencl_module
        memory_flags = pyopencl.mem_flags
        read_only_copy = memory_flags.READ_ONLY | memory_flags.COPY_HOST_PTR

        names = ["w1", "b1", "w2", "b2", "w3", "b3"]
        arrays = [
            self.weights.w1,
            self.weights.b1,
            self.weights.w2,
            self.weights.b2,
            self.weights.w3,
            self.weights.b3,
        ]

        for index in range(len(names)):
            flat = arrays[index].ravel()
            buffer_on_device = pyopencl.Buffer(
                self.context, read_only_copy, hostbuf=flat
            )
            self.device_buffers[names[index]] = buffer_on_device

    # -- the public evaluation methods ------------------------------------

    def evaluate_fen(self, fen_string):
        """Score one position. Returns centipawns from White's point of view."""
        scores = self.evaluate_many_fens([fen_string])
        return scores[0]

    def evaluate_many_fens(self, list_of_fen_strings):
        """
        Score many positions in one go. This is where OpenCL earns its place:
        all the positions travel through the network side by side.
        """
        if not self.is_running:
            raise RuntimeError("Engine was not started. Call start() first.")

        how_many = len(list_of_fen_strings)
        if how_many == 0:
            return []

        # Very large batches are split so we never blow up device memory.
        biggest = parameters.NN_MAX_BATCH_SIZE
        if how_many > biggest:
            all_scores = []
            start_at = 0
            while start_at < how_many:
                piece = list_of_fen_strings[start_at:start_at + biggest]
                all_scores.extend(self.evaluate_many_fens(piece))
                start_at = start_at + biggest
            return all_scores

        input_matrix = self.encoder.encode_many_fens(list_of_fen_strings)
        return self.run_network_on_device(input_matrix)

    def evaluate_encoded_batch(self, input_matrix):
        """
        Score a batch that has already been encoded. Used by callers that
        built the vectors themselves.
        """
        if not self.is_running:
            raise RuntimeError("Engine was not started. Call start() first.")
        return self.run_network_on_device(np.ascontiguousarray(input_matrix, dtype=np.float32))

    # -- the actual OpenCL work ------------------------------------------

    def run_network_on_device(self, input_matrix):
        """
        Push one batch through all three layers plus the final squash.
        Returns a plain Python list of floats.
        """
        pyopencl = self.opencl_module
        memory_flags = pyopencl.mem_flags
        batch_size = input_matrix.shape[0]

        # Send the boards to the device.
        input_buffer = pyopencl.Buffer(
            self.context,
            memory_flags.READ_ONLY | memory_flags.COPY_HOST_PTR,
            hostbuf=input_matrix.ravel(),
        )

        # Layer 1 : 776 -> 256, with ReLU
        hidden_1_buffer = self.make_empty_buffer(batch_size * parameters.NN_HIDDEN_1_SIZE)
        self.run_dense_layer(
            kernel=self.kernels["dense_relu"],
            input_buffer=input_buffer,
            weight_buffer=self.device_buffers["w1"],
            bias_buffer=self.device_buffers["b1"],
            output_buffer=hidden_1_buffer,
            batch_size=batch_size,
            in_size=parameters.NN_INPUT_SIZE,
            out_size=parameters.NN_HIDDEN_1_SIZE,
        )

        # Layer 2 : 256 -> 32, with ReLU
        hidden_2_buffer = self.make_empty_buffer(batch_size * parameters.NN_HIDDEN_2_SIZE)
        self.run_dense_layer(
            kernel=self.kernels["dense_relu"],
            input_buffer=hidden_1_buffer,
            weight_buffer=self.device_buffers["w2"],
            bias_buffer=self.device_buffers["b2"],
            output_buffer=hidden_2_buffer,
            batch_size=batch_size,
            in_size=parameters.NN_HIDDEN_1_SIZE,
            out_size=parameters.NN_HIDDEN_2_SIZE,
        )

        # Layer 3 : 32 -> 1, no activation
        raw_buffer = self.make_empty_buffer(batch_size * parameters.NN_OUTPUT_SIZE)
        self.run_dense_layer(
            kernel=self.kernels["dense_linear"],
            input_buffer=hidden_2_buffer,
            weight_buffer=self.device_buffers["w3"],
            bias_buffer=self.device_buffers["b3"],
            output_buffer=raw_buffer,
            batch_size=batch_size,
            in_size=parameters.NN_HIDDEN_2_SIZE,
            out_size=parameters.NN_OUTPUT_SIZE,
        )

        # Final squash into centipawns.
        centipawn_buffer = self.make_empty_buffer(batch_size)
        self.kernels["squash_to_centipawns"](
            self.queue,
            (batch_size,),
            parameters.OPENCL_LOCAL_WORK_SIZE,
            raw_buffer,
            centipawn_buffer,
            np.float32(parameters.NN_TANH_SCALE),
            np.float32(parameters.NN_OUTPUT_SCALE),
        )

        # Bring the answers back to the host.
        answers = np.empty(batch_size, dtype=np.float32)
        pyopencl.enqueue_copy(self.queue, answers, centipawn_buffer)
        self.queue.finish()

        return [float(value) for value in answers]

    def run_dense_layer(self, kernel, input_buffer, weight_buffer, bias_buffer,
                        output_buffer, batch_size, in_size, out_size):
        """Launch one dense-layer kernel. One work-item per output number."""
        global_work_size = (batch_size, out_size)
        kernel(
            self.queue,
            global_work_size,
            parameters.OPENCL_LOCAL_WORK_SIZE,
            input_buffer,
            weight_buffer,
            bias_buffer,
            output_buffer,
            np.int32(in_size),
            np.int32(out_size),
        )

    def make_empty_buffer(self, how_many_floats):
        """Allocate scratch space on the device for intermediate results."""
        pyopencl = self.opencl_module
        number_of_bytes = how_many_floats * 4      # a float32 is 4 bytes
        return pyopencl.Buffer(
            self.context, pyopencl.mem_flags.READ_WRITE, size=number_of_bytes
        )

    # -- information for the sidebar and the logs -------------------------

    def describe_device(self):
        """A one-line description of what we are running on."""
        if not self.is_running:
            return "OpenCL engine is not running. " + self.last_error_message

        device_name = self.device.name.strip()
        platform_name = self.device.platform.name.strip()
        compute_units = self.device.max_compute_units
        return (
            "OpenCL | "
            + device_name
            + " | platform: " + platform_name
            + " | compute units: " + str(compute_units)
        )

    def describe_network(self):
        return (
            str(parameters.NN_INPUT_SIZE) + " -> "
            + str(parameters.NN_HIDDEN_1_SIZE) + " (ReLU) -> "
            + str(parameters.NN_HIDDEN_2_SIZE) + " (ReLU) -> "
            + str(parameters.NN_OUTPUT_SIZE) + " (tanh squash)"
        )


class NumpyEngine:
    """
    The exact same network, computed with NumPy on the CPU.

    This exists only so the demo still works on a machine with no OpenCL
    driver at all. It has the same method names as OpenCLEngine, so nothing
    else in the project needs to know which one it is talking to.
    """

    def __init__(self):
        self.encoder = board_encoder.BoardEncoder()
        self.weights = EngineWeights()
        self.is_running = False
        self.backend_name = "NumPy (CPU fallback)"
        self.last_error_message = ""

    def start(self):
        try:
            self.weights.load_from_disk()
        except Exception as problem:
            self.last_error_message = str(problem)
            return False
        self.is_running = True
        return True

    def evaluate_fen(self, fen_string):
        return self.evaluate_many_fens([fen_string])[0]

    def evaluate_many_fens(self, list_of_fen_strings):
        if len(list_of_fen_strings) == 0:
            return []
        input_matrix = self.encoder.encode_many_fens(list_of_fen_strings)
        return self.evaluate_encoded_batch(input_matrix)

    def evaluate_encoded_batch(self, input_matrix):
        hidden_1 = np.maximum(input_matrix.dot(self.weights.w1.T) + self.weights.b1, 0.0)
        hidden_2 = np.maximum(hidden_1.dot(self.weights.w2.T) + self.weights.b2, 0.0)
        raw = hidden_2.dot(self.weights.w3.T) + self.weights.b3
        squashed = np.tanh(raw / parameters.NN_TANH_SCALE) * parameters.NN_OUTPUT_SCALE
        return [float(value) for value in squashed.ravel()]

    def describe_device(self):
        return "NumPy CPU fallback (no OpenCL device was available)"

    def describe_network(self):
        return (
            str(parameters.NN_INPUT_SIZE) + " -> "
            + str(parameters.NN_HIDDEN_1_SIZE) + " (ReLU) -> "
            + str(parameters.NN_HIDDEN_2_SIZE) + " (ReLU) -> "
            + str(parameters.NN_OUTPUT_SIZE) + " (tanh squash)"
        )


def build_engine():
    """
    Try OpenCL first. If that fails and the fallback is allowed in
    parameters.py, return the NumPy engine instead.

    Returns a tuple: (engine, message_for_the_user)
    """
    opencl_engine = OpenCLEngine()
    if opencl_engine.start():
        return opencl_engine, "OpenCL engine started."

    problem = opencl_engine.last_error_message

    if not parameters.OPENCL_ALLOW_NUMPY_FALLBACK:
        raise RuntimeError("OpenCL engine failed to start: " + problem)

    numpy_engine = NumpyEngine()
    if numpy_engine.start():
        return numpy_engine, "OpenCL unavailable (" + problem + "). Using NumPy fallback."

    raise RuntimeError(
        "Neither engine could start.\nOpenCL said: " + problem
        + "\nNumPy said: " + numpy_engine.last_error_message
    )


if __name__ == "__main__":
    # Running this file directly is a quick smoke test of the OpenCL path.
    engine, message = build_engine()
    print(message)
    print(engine.describe_device())
    print(engine.describe_network())
    print("")
    print("Starting position score : "
          + str(round(engine.evaluate_fen(parameters.CHESS_START_FEN), 2))
          + " centipawns")
