"""
tools/build_weights.py
======================
Creates the starter weight file the OpenCL engine loads.

WHY THIS FILE EXISTS
--------------------
A neural network with random weights outputs nonsense. That would make the
whole demo useless on day one. So instead of random numbers, we *build*
weights that make the network compute a classic hand-crafted chess
evaluation: material value plus piece-square tables.

The clever part is that this is still a real, ordinary, trainable neural
network. We are just choosing a sensible starting point instead of a random
one. Later you can train it on real games and the same OpenCL engine keeps
working with no code changes.

HOW WE MAKE ReLU BEHAVE
-----------------------
ReLU throws away negative numbers, which is a problem because a chess score
can be negative. We use a standard trick: carry the score in TWO neurons,
one for the positive part and one for the negative part.

    relu(x) - relu(-x)  ==  x     for every x

So:
  Layer 1, neuron 0 = relu( +score )
  Layer 1, neuron 1 = relu( -score )
  Layer 2, neuron 0 = relu( n0 - n1 ) = relu( +score )
  Layer 2, neuron 1 = relu( n1 - n0 ) = relu( -score )
  Output            = n0 - n1        = score        <- exact, no loss

Every other neuron gets small random values. They contribute nothing to the
output right now (their onward weights are zero) but they are there as spare
capacity for training later.

RUN IT LIKE THIS
----------------
    python tools/build_weights.py
"""

import os
import sys

import numpy as np

# Make sure we can import parameters.py from the project root.
THIS_FOLDER = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_FOLDER)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import parameters


# ---------------------------------------------------------------------------
# The chess knowledge. Values are in centipawns (100 = one pawn).
# ---------------------------------------------------------------------------

PIECE_VALUES = {
    "pawn": 100,
    "knight": 320,
    "bishop": 330,
    "rook": 500,
    "queen": 900,
    "king": 0,
}

# Each table is written the way a chess board is printed: the FIRST row of
# numbers is rank 8 (Black's back rank), the LAST row is rank 1 (White's back
# rank). The numbers are bonuses for a WHITE piece standing there.

PAWN_TABLE = [
     0,   0,   0,   0,   0,   0,   0,   0,
    50,  50,  50,  50,  50,  50,  50,  50,
    10,  10,  20,  30,  30,  20,  10,  10,
     5,   5,  10,  25,  25,  10,   5,   5,
     0,   0,   0,  20,  20,   0,   0,   0,
     5,  -5, -10,   0,   0, -10,  -5,   5,
     5,  10,  10, -20, -20,  10,  10,   5,
     0,   0,   0,   0,   0,   0,   0,   0,
]

KNIGHT_TABLE = [
   -50, -40, -30, -30, -30, -30, -40, -50,
   -40, -20,   0,   0,   0,   0, -20, -40,
   -30,   0,  10,  15,  15,  10,   0, -30,
   -30,   5,  15,  20,  20,  15,   5, -30,
   -30,   0,  15,  20,  20,  15,   0, -30,
   -30,   5,  10,  15,  15,  10,   5, -30,
   -40, -20,   0,   5,   5,   0, -20, -40,
   -50, -40, -30, -30, -30, -30, -40, -50,
]

BISHOP_TABLE = [
   -20, -10, -10, -10, -10, -10, -10, -20,
   -10,   0,   0,   0,   0,   0,   0, -10,
   -10,   0,   5,  10,  10,   5,   0, -10,
   -10,   5,   5,  10,  10,   5,   5, -10,
   -10,   0,  10,  10,  10,  10,   0, -10,
   -10,  10,  10,  10,  10,  10,  10, -10,
   -10,   5,   0,   0,   0,   0,   5, -10,
   -20, -10, -10, -10, -10, -10, -10, -20,
]

ROOK_TABLE = [
     0,   0,   0,   0,   0,   0,   0,   0,
     5,  10,  10,  10,  10,  10,  10,   5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
     0,   0,   0,   5,   5,   0,   0,   0,
]

QUEEN_TABLE = [
   -20, -10, -10,  -5,  -5, -10, -10, -20,
   -10,   0,   0,   0,   0,   0,   0, -10,
   -10,   0,   5,   5,   5,   5,   0, -10,
    -5,   0,   5,   5,   5,   5,   0,  -5,
     0,   0,   5,   5,   5,   5,   0,  -5,
   -10,   5,   5,   5,   5,   5,   0, -10,
   -10,   0,   5,   0,   0,   0,   0, -10,
   -20, -10, -10,  -5,  -5, -10, -10, -20,
]

KING_TABLE = [
   -30, -40, -40, -50, -50, -40, -40, -30,
   -30, -40, -40, -50, -50, -40, -40, -30,
   -30, -40, -40, -50, -50, -40, -40, -30,
   -30, -40, -40, -50, -50, -40, -40, -30,
   -20, -30, -30, -40, -40, -30, -30, -20,
   -10, -20, -20, -20, -20, -20, -20, -10,
    20,  20,   0,   0,   0,   0,  20,  20,
    20,  30,  10,   0,   0,  10,  30,  20,
]

# The order here MUST match the plane order used in board_encoder.py.
PIECE_ORDER = ["pawn", "knight", "bishop", "rook", "queen", "king"]
PIECE_TABLES = {
    "pawn": PAWN_TABLE,
    "knight": KNIGHT_TABLE,
    "bishop": BISHOP_TABLE,
    "rook": ROOK_TABLE,
    "queen": QUEEN_TABLE,
    "king": KING_TABLE,
}


class WeightBuilder:
    """Builds and saves the starter weights for the evaluation network."""

    def __init__(self):
        self.input_size = parameters.NN_INPUT_SIZE
        self.hidden_1_size = parameters.NN_HIDDEN_1_SIZE
        self.hidden_2_size = parameters.NN_HIDDEN_2_SIZE
        self.output_size = parameters.NN_OUTPUT_SIZE
        self.noise_strength = parameters.NN_NOISE_STRENGTH
        self.random_number_maker = np.random.RandomState(parameters.NN_RANDOM_SEED)

    # -- step 1 : the chess knowledge as one long vector -------------------

    def table_index_to_square_number(self, table_index):
        """
        The tables above are written with rank 8 first.
        python-chess numbers squares with a1 = 0 and h8 = 63.
        This converts between the two.
        """
        row_in_table = table_index // 8       # 0 means rank 8
        column_in_table = table_index % 8     # 0 means file a
        rank_number = 7 - row_in_table        # 7 means rank 8
        return rank_number * 8 + column_in_table

    def build_score_vector(self):
        """
        Build one vector of length 776 where entry i is "how many centipawns
        is White better by, if input number i is 1.0".

        This vector, dotted with an encoded board, gives the classic
        material + piece-square-table evaluation.
        """
        score_vector = np.zeros(self.input_size, dtype=np.float32)

        for plane_offset in range(6):
            piece_name = PIECE_ORDER[plane_offset]
            piece_value = PIECE_VALUES[piece_name]
            table = PIECE_TABLES[piece_name]

            for table_index in range(64):
                square_number = self.table_index_to_square_number(table_index)
                square_bonus = table[table_index]
                total_for_white = piece_value + square_bonus

                # White plane: plane_offset, good for White, so positive.
                white_position = plane_offset * 64 + square_number
                score_vector[white_position] = float(total_for_white)

                # Black plane: plane_offset + 6.
                # A black piece on square S is worth what a white piece would
                # be worth on the vertically mirrored square, but negative.
                mirrored_square = self.mirror_square_vertically(square_number)
                black_position = (plane_offset + 6) * 64 + mirrored_square
                score_vector[black_position] = -float(total_for_white)

        return score_vector

    def mirror_square_vertically(self, square_number):
        """a1 becomes a8, e2 becomes e7, and so on."""
        rank_number = square_number // 8
        file_number = square_number % 8
        return (7 - rank_number) * 8 + file_number

    # -- step 2 : turn that vector into network weights --------------------

    def build_all_weights(self):
        """Returns a dictionary with w1, b1, w2, b2, w3, b3."""
        score_vector = self.build_score_vector()

        # ---- layer 1 : shape (256, 776) ----
        w1 = self.small_random_numbers(self.hidden_1_size, self.input_size)
        w1[0] = score_vector           # neuron 0 carries +score
        w1[1] = -score_vector          # neuron 1 carries -score
        b1 = np.zeros(self.hidden_1_size, dtype=np.float32)

        # ---- layer 2 : shape (32, 256) ----
        w2 = self.small_random_numbers(self.hidden_2_size, self.hidden_1_size)
        # Neuron 0 rebuilds +score, neuron 1 rebuilds -score.
        # Every other column is set to zero so the random neurons above cannot
        # leak into the score. They stay available for training.
        w2[0] = np.zeros(self.hidden_1_size, dtype=np.float32)
        w2[0][0] = 1.0
        w2[0][1] = -1.0
        w2[1] = np.zeros(self.hidden_1_size, dtype=np.float32)
        w2[1][0] = -1.0
        w2[1][1] = 1.0
        b2 = np.zeros(self.hidden_2_size, dtype=np.float32)

        # ---- layer 3 : shape (1, 32) ----
        w3 = np.zeros((self.output_size, self.hidden_2_size), dtype=np.float32)
        w3[0][0] = 1.0
        w3[0][1] = -1.0
        b3 = np.zeros(self.output_size, dtype=np.float32)

        return {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": w3, "b3": b3}

    def small_random_numbers(self, rows, columns):
        """A block of small random numbers, used for the spare neurons."""
        raw = self.random_number_maker.randn(rows, columns)
        return (raw * self.noise_strength).astype(np.float32)

    # -- step 3 : save --------------------------------------------------

    def save_weights_to_disk(self, weights):
        parameters.make_sure_folders_exist()
        np.savez(
            parameters.WEIGHTS_FILE,
            w1=weights["w1"],
            b1=weights["b1"],
            w2=weights["w2"],
            b2=weights["b2"],
            w3=weights["w3"],
            b3=weights["b3"],
        )
        return parameters.WEIGHTS_FILE


def run():
    """Build the weights and write them to the file named in parameters.py."""
    builder = WeightBuilder()
    weights = builder.build_all_weights()
    where = builder.save_weights_to_disk(weights)

    print("Starter weights written to:")
    print("   " + where)
    print("")
    print("Shapes:")
    for name in ["w1", "b1", "w2", "b2", "w3", "b3"]:
        print("   " + name + " -> " + str(weights[name].shape))

    # A quick self-check so you know it worked.
    check_the_maths(weights)


def check_the_maths(weights):
    """
    Run the starting position through the network by hand (NumPy only) and
    print the answer. A balanced starting position should score about 0.
    """
    import board_encoder

    encoder = board_encoder.BoardEncoder()
    start_vector = encoder.encode_fen(parameters.CHESS_START_FEN)

    hidden_1 = np.maximum(weights["w1"].dot(start_vector) + weights["b1"], 0.0)
    hidden_2 = np.maximum(weights["w2"].dot(hidden_1) + weights["b2"], 0.0)
    raw = weights["w3"].dot(hidden_2) + weights["b3"]
    centipawns = np.tanh(raw / parameters.NN_TANH_SCALE) * parameters.NN_OUTPUT_SCALE

    print("")
    print("Self-check on the starting position:")
    print("   raw network output  = " + str(round(float(raw[0]), 3)))
    print("   centipawn score     = " + str(round(float(centipawns[0]), 3)))
    print("   (should be very close to 0 because the position is symmetrical)")


if __name__ == "__main__":
    run()
