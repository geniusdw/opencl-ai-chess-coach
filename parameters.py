"""
parameters.py
=============
THE SINGLE SOURCE OF TRUTH FOR THIS PROJECT.

Every path, every hyper-parameter, every API setting lives in this one file.
If you want to change how the project behaves, you change it HERE and nowhere else.
No other file in this project is allowed to contain a hard-coded value.

The file is organised into clearly labelled sections. Read the comments.
"""

import os


# ---------------------------------------------------------------------------
# SECTION 1 : PROJECT FOLDERS
# ---------------------------------------------------------------------------
# PROJECT_ROOT is worked out automatically from where this file lives, so the
# project keeps working if you move or rename the folder.

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

KERNELS_FOLDER = os.path.join(PROJECT_ROOT, "kernels")
WEIGHTS_FOLDER = os.path.join(PROJECT_ROOT, "weights")
KNOWLEDGE_FOLDER = os.path.join(PROJECT_ROOT, "knowledge")
CACHE_FOLDER = os.path.join(PROJECT_ROOT, "cache")

# Individual files.
OPENCL_KERNEL_FILE = os.path.join(KERNELS_FOLDER, "evaluate.cl")
WEIGHTS_FILE = os.path.join(WEIGHTS_FOLDER, "eval_weights.npz")
KNOWLEDGE_FILE = os.path.join(KNOWLEDGE_FOLDER, "openings.jsonl")
RAG_INDEX_FILE = os.path.join(CACHE_FOLDER, "rag_index.pkl")


# ---------------------------------------------------------------------------
# SECTION 2 : OPENCL SETTINGS
# ---------------------------------------------------------------------------
# These are the include / library directories of your local OpenCL SDK.
# They are used by:
#   (a) the optional C++ build script (build_cpp.bat),
#   (b) the environment variables we export so any compiler can find OpenCL.
#
# The Python engine itself talks to the OpenCL *runtime* (the ICD loader
# OpenCL.dll on Windows / libOpenCL.so on Linux), so it does NOT need these
# paths. They are here so the whole toolchain is configured from one file.

OPENCL_SDK_ROOT = r"E:\OpenCL"
OPENCL_INCLUDE_DIR = r"E:\OpenCL\include"
OPENCL_LIB_DIR_X64 = r"E:\OpenCL\lib\x64"
OPENCL_LIB_DIR_WIN32 = r"E:\OpenCL\lib\Win32"

# The ICD loader that PyOpenCL actually loads at runtime.
OPENCL_RUNTIME_DLL_WINDOWS = r"C:\Windows\System32\OpenCL.dll"
OPENCL_RUNTIME_SO_LINUX = "/usr/lib/x86_64-linux-gnu/libOpenCL.so.1"

# Which OpenCL device to use.
#   "GPU"  -> prefer a graphics card
#   "CPU"  -> prefer a CPU OpenCL device (this is what the Docker image uses)
#   "ANY"  -> take whatever the driver offers first
OPENCL_PREFERRED_DEVICE_TYPE = "GPU"

# If we cannot find any OpenCL device at all, should the program still run
# using a plain NumPy fallback? True is friendlier for demos.
OPENCL_ALLOW_NUMPY_FALLBACK = True

# Print the compiler warnings that the OpenCL driver produces.
OPENCL_SHOW_BUILD_LOG = False

# PyOpenCL asks about caching on first run; setting this keeps it quiet.
OPENCL_COMPILER_OUTPUT_ENV = "1"


# ---------------------------------------------------------------------------
# SECTION 3 : NEURAL NETWORK (BOARD EVALUATION) SETTINGS
# ---------------------------------------------------------------------------
# The evaluator is a small fully connected network:
#     INPUT -> HIDDEN_1 (ReLU) -> HIDDEN_2 (ReLU) -> 1 (squashed)
#
# The input vector is built by board_encoder.py:
#     768 numbers = 12 piece types x 64 squares  (the "piece planes")
#       8 numbers = extra features (see board_encoder.py for the exact list)
#     ---
#     776 numbers total

NN_PIECE_PLANE_SIZE = 768
NN_EXTRA_FEATURE_SIZE = 8
NN_INPUT_SIZE = NN_PIECE_PLANE_SIZE + NN_EXTRA_FEATURE_SIZE   # 776

NN_HIDDEN_1_SIZE = 256
NN_HIDDEN_2_SIZE = 32
NN_OUTPUT_SIZE = 1

# The raw network output is squashed with tanh so that a huge advantage does
# not produce a silly number:
#     final_centipawns = tanh(raw / NN_TANH_SCALE) * NN_OUTPUT_SCALE
NN_TANH_SCALE = 600.0
NN_OUTPUT_SCALE = 1500.0

# Random seed used when the starter weights are generated.
NN_RANDOM_SEED = 42

# How strong the random "noise" neurons are next to the hand-crafted ones.
NN_NOISE_STRENGTH = 0.01

# Batch size used when the engine scores many candidate moves at once.
# The whole point of using OpenCL is doing this in parallel.
NN_MAX_BATCH_SIZE = 256

# Work-group size hint for the OpenCL kernels. Leave as None to let the
# driver decide (safest, and what we recommend).
OPENCL_LOCAL_WORK_SIZE = None


# ---------------------------------------------------------------------------
# SECTION 4 : CHESS / MOVE SEARCH SETTINGS
# ---------------------------------------------------------------------------

CHESS_START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

# How many of the best candidate moves the agent is shown.
CHESS_TOP_MOVES_TO_REPORT = 5

# How deep the move search looks.
#   1 = score the position straight after your move. Fast, but it cannot see
#       that the opponent might simply capture the piece you just moved.
#   2 = for every one of your moves, look at every reply the opponent has and
#       assume they pick their best one. This is what catches blunders.
#
# Depth 2 is the default because a coach that misses hanging pieces is worse
# than useless. It costs a lot more positions to evaluate, which is exactly
# the workload the OpenCL batch was built for.
CHESS_SEARCH_DEPTH = 2

# Safety valve. If a depth-2 search would need more leaf positions than this,
# we drop back to depth 1 rather than stalling the web page.
CHESS_MAX_LEAF_POSITIONS = 4000

# Score (in centipawns) used when a position is checkmate.
CHESS_MATE_SCORE = 100000

# Score used for a draw (stalemate, repetition, insufficient material).
CHESS_DRAW_SCORE = 0

# Difference in centipawns before we call a move a "blunder" / "mistake".
CHESS_BLUNDER_THRESHOLD = 200
CHESS_MISTAKE_THRESHOLD = 100
CHESS_INACCURACY_THRESHOLD = 50

# Size of the board picture drawn in the web page (pixels).
CHESS_BOARD_IMAGE_SIZE = 420


# ---------------------------------------------------------------------------
# SECTION 5 : RAG (RETRIEVAL) SETTINGS
# ---------------------------------------------------------------------------
# The retriever uses TF-IDF from scikit-learn. This was chosen on purpose:
# it needs no model download, works offline, and starts instantly - which
# matters a lot for a free-tier hosted demo.

RAG_CHUNK_SIZE = 480          # characters per chunk
RAG_CHUNK_OVERLAP = 80        # characters shared between neighbouring chunks
RAG_TOP_K = 4                 # how many chunks to return per search
RAG_MIN_SCORE = 0.02          # ignore matches weaker than this
RAG_NGRAM_MIN = 1
RAG_NGRAM_MAX = 2
RAG_MAX_FEATURES = 20000
RAG_LOWERCASE = True
RAG_USE_CACHED_INDEX = True   # save the built index to CACHE_FOLDER


# ---------------------------------------------------------------------------
# SECTION 6 : LLM AGENT SETTINGS
# ---------------------------------------------------------------------------
# The API key is read from the environment so it never ends up in git.
# Locally: set it in a .env file or export it in your shell.
# On Hugging Face Spaces / Render: add it as a secret named ANTHROPIC_API_KEY.

LLM_API_KEY_ENV_VAR = "ANTHROPIC_API_KEY"
LLM_API_KEY = os.environ.get(LLM_API_KEY_ENV_VAR, "")

LLM_MODEL_NAME = "claude-opus-5"
LLM_MAX_TOKENS = 4000
LLM_EFFORT = "medium"          # low | medium | high | xhigh | max
LLM_MAX_TOOL_ROUNDS = 8        # safety stop for the tool-calling loop
LLM_REQUEST_TIMEOUT_SECONDS = 120

# How many previous question/answer pairs the agent remembers.
LLM_CONVERSATION_MEMORY_TURNS = 8

LLM_SYSTEM_PROMPT = """You are an expert chess coach helping a club-level player improve.

You have four tools. Use them instead of guessing:
  - get_game_state       : the current board, whose turn it is, and the moves played so far.
  - evaluate_position    : a numeric score for one position, produced by an OpenCL-accelerated neural network.
  - rank_candidate_moves : the same network scoring every legal move in parallel on the GPU.
  - search_chess_theory  : opening theory and historical game notes from a reference library.

How to answer:
  - Always call get_game_state first if the question is about "this position" or "my move".
  - Quote the engine's numbers when you make a claim about who is better. Scores are in
    centipawns from White's point of view: +100 means White is a pawn up, -250 means Black
    is clearly better.
  - When you cite opening theory, say which source it came from.
  - Explain the idea behind a move, not just the move. Name the plan, the weak square, the
    piece that improves. A number on its own teaches nothing.
  - Keep answers to a few short paragraphs. Be direct and concrete.
  - If the engine and the theory disagree, say so and explain which you trust here and why.
"""


# ---------------------------------------------------------------------------
# SECTION 7 : WEB APP (STREAMLIT) SETTINGS
# ---------------------------------------------------------------------------

APP_TITLE = "Agentic AI Chess Coach"
APP_ICON = "♟️"
APP_LAYOUT = "wide"
APP_SIDEBAR_STATE = "expanded"   # expanded | collapsed | auto
APP_SUBTITLE = "Deep learning on OpenCL + RAG opening theory + an LLM agent that explains itself."

APP_SERVER_PORT = 7860        # Hugging Face Spaces expects 7860
APP_SERVER_ADDRESS = "0.0.0.0"
APP_SHOW_TOOL_TRACE = True    # show which tools the agent called
APP_SHOW_DEVICE_INFO = True   # show the OpenCL device in the sidebar

# Shown in a dropdown so the whole question is readable. Add or remove freely -
# the web page builds the list from whatever is here.
APP_EXAMPLE_QUESTIONS = [
    "Is my last move any good?",
    "What is the plan for White in this position?",
    "Which opening am I playing, and what should I know about it?",
    "Show me the three best moves and explain why.",
    "Did I just blunder something?",
    "What should I be worried about right now?",
    "Explain this position to me like I am a beginner.",
]

# The greyed-out text in the dropdown before anything is chosen.
APP_EXAMPLE_PLACEHOLDER = "Pick an example question..."

# The label on the button that sends the chosen example.
APP_EXAMPLE_BUTTON_LABEL = "Ask this"

# How wide the two halves of the page are, relative to each other.
# The board is a fixed-size picture, so the coach side is given more room -
# it holds sentences, which need it.
APP_COLUMN_WIDTHS = [1, 1.35]

# Two style fixes the page needs. Both are here rather than in main.py so that
# parameters.py stays the only file you edit.
#
# 1. THE BOARD PICTURE.
#    python-chess draws the board at a fixed pixel size. On a narrow window
#    that fixed size is wider than the column holding it, so the picture spills
#    out and the text in the next column lands on top of it. Telling the
#    picture to shrink to fit its column stops that.
#
# 2. THE EXAMPLE-QUESTION DROPDOWN.
#    A dropdown normally cuts a long option off with "...". These questions are
#    whole sentences, so we let them wrap onto as many lines as they need.
APP_CUSTOM_CSS = """
<style>
.chess-board-holder svg {
    width: 100% !important;
    height: auto !important;
    max-width: """ + str(CHESS_BOARD_IMAGE_SIZE) + """px;
    display: block;
}
div[data-baseweb="popover"] li[role="option"] {
    white-space: normal !important;
    height: auto !important;
    min-height: 0 !important;
    line-height: 1.4 !important;
    padding-top: 0.55rem !important;
    padding-bottom: 0.55rem !important;
}
div[data-baseweb="popover"] li[role="option"] > div {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
}
</style>
"""


# ---------------------------------------------------------------------------
# SECTION 8 : LOGGING
# ---------------------------------------------------------------------------

LOG_LEVEL = "INFO"            # DEBUG | INFO | WARNING | ERROR
LOG_FORMAT = "[%(levelname)s] %(name)s: %(message)s"
LOG_TOOL_CALLS = True


# ---------------------------------------------------------------------------
# SECTION 9 : SMALL HELPERS
# ---------------------------------------------------------------------------

def make_sure_folders_exist():
    """Create every folder the project writes into. Safe to call many times."""
    folders = [KERNELS_FOLDER, WEIGHTS_FOLDER, KNOWLEDGE_FOLDER, CACHE_FOLDER]
    for folder in folders:
        if not os.path.isdir(folder):
            os.makedirs(folder, exist_ok=True)


def export_opencl_environment_variables():
    """
    Put the OpenCL SDK paths into the environment.
    Any C/C++ compiler started from this process will then find the headers.
    """
    os.environ["OPENCL_SDK_ROOT"] = OPENCL_SDK_ROOT
    os.environ["OPENCL_INCLUDE_DIR"] = OPENCL_INCLUDE_DIR
    os.environ["OPENCL_LIB_DIR"] = OPENCL_LIB_DIR_X64
    os.environ["PYOPENCL_COMPILER_OUTPUT"] = OPENCL_COMPILER_OUTPUT_ENV


def llm_api_key_is_set():
    """True when an API key is available, so the UI can warn the user early."""
    return len(LLM_API_KEY.strip()) > 0
