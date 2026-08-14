"""
board_encoder.py
================
Turns a chess position (a FEN string) into a list of numbers the neural
network can read.

There is one class here: BoardEncoder.
It has one job and it does it in a very plain way.

THE ENCODING
------------
Every position becomes 776 numbers:

  Numbers 0 .. 767   ->  the "piece planes".
                         12 piece types x 64 squares.
                         A 1.0 means "this piece type is on this square",
                         everything else is 0.0.
                         Plane order is:
                             0 = white pawn      6 = black pawn
                             1 = white knight    7 = black knight
                             2 = white bishop    8 = black bishop
                             3 = white rook      9 = black rook
                             4 = white queen    10 = black queen
                             5 = white king     11 = black king

  Numbers 768 .. 775 ->  eight extra facts about the position:
                         768 = 1.0 if it is White to move, else 0.0
                         769 = 1.0 if White can still castle king-side
                         770 = 1.0 if White can still castle queen-side
                         771 = 1.0 if Black can still castle king-side
                         772 = 1.0 if Black can still castle queen-side
                         773 = 1.0 if there is an en-passant square
                         774 = halfmove clock, divided by 100
                         775 = "how far into the game we are", 0.0 to 1.0

Everything is always written from White's point of view, so a positive
score always means "good for White".
"""

import numpy as np
import chess

import parameters


class BoardEncoder:
    """Converts FEN strings into numpy arrays for the neural network."""

    def __init__(self):
        self.piece_plane_size = parameters.NN_PIECE_PLANE_SIZE
        self.extra_feature_size = parameters.NN_EXTRA_FEATURE_SIZE
        self.input_size = parameters.NN_INPUT_SIZE

        # Which plane each piece type belongs to.
        # chess.PAWN is 1, chess.KNIGHT is 2, ... chess.KING is 6.
        # We subtract 1 to get 0..5, then add 6 for black pieces.
        self.piece_types_in_order = [
            chess.PAWN,
            chess.KNIGHT,
            chess.BISHOP,
            chess.ROOK,
            chess.QUEEN,
            chess.KING,
        ]

        # Used to guess how far into the game we are.
        self.starting_piece_count = 32.0

    # -- the two methods you will actually call ---------------------------

    def encode_fen(self, fen_string):
        """
        Take one FEN string, give back one numpy array of length 776.
        """
        board = chess.Board(fen_string)
        return self.encode_board(board)

    def encode_many_fens(self, list_of_fen_strings):
        """
        Take a list of FEN strings, give back one 2D numpy array of shape
        (how many positions, 776).

        This is the method the OpenCL engine uses when it wants to score
        every legal move at the same time.
        """
        how_many = len(list_of_fen_strings)
        result = np.zeros((how_many, self.input_size), dtype=np.float32)
        for row_number in range(how_many):
            result[row_number] = self.encode_fen(list_of_fen_strings[row_number])
        return result

    # -- the work ---------------------------------------------------------

    def encode_board(self, board):
        """
        Take a python-chess Board object, give back the 776 numbers.
        """
        vector = np.zeros(self.input_size, dtype=np.float32)

        self.fill_in_piece_planes(board, vector)
        self.fill_in_extra_features(board, vector)

        return vector

    def fill_in_piece_planes(self, board, vector):
        """Write the 768 piece-plane numbers into the vector."""
        for square_number in range(64):
            piece = board.piece_at(square_number)
            if piece is None:
                continue

            plane_number = self.work_out_plane_number(piece)
            position_in_vector = plane_number * 64 + square_number
            vector[position_in_vector] = 1.0

    def work_out_plane_number(self, piece):
        """Given a piece, say which of the 12 planes it belongs to."""
        # piece.piece_type is 1..6, so minus 1 gives us 0..5.
        base_plane = piece.piece_type - 1
        if piece.color == chess.WHITE:
            return base_plane
        return base_plane + 6

    def fill_in_extra_features(self, board, vector):
        """Write the 8 extra numbers into the end of the vector."""
        start = self.piece_plane_size

        # 768 - whose turn it is
        if board.turn == chess.WHITE:
            vector[start + 0] = 1.0
        else:
            vector[start + 0] = 0.0

        # 769 to 772 - castling rights
        if board.has_kingside_castling_rights(chess.WHITE):
            vector[start + 1] = 1.0
        if board.has_queenside_castling_rights(chess.WHITE):
            vector[start + 2] = 1.0
        if board.has_kingside_castling_rights(chess.BLACK):
            vector[start + 3] = 1.0
        if board.has_queenside_castling_rights(chess.BLACK):
            vector[start + 4] = 1.0

        # 773 - is there an en-passant capture available
        if board.ep_square is not None:
            vector[start + 5] = 1.0

        # 774 - halfmove clock (the 50-move rule counter), scaled down
        vector[start + 6] = float(board.halfmove_clock) / 100.0

        # 775 - how far into the game we are, from 0.0 (start) to 1.0 (bare kings)
        pieces_left = float(len(board.piece_map()))
        progress = 1.0 - (pieces_left / self.starting_piece_count)
        if progress < 0.0:
            progress = 0.0
        if progress > 1.0:
            progress = 1.0
        vector[start + 7] = progress

    # -- helpers used by the weight builder and by tests -------------------

    def describe_encoding(self):
        """A short human-readable summary. Handy for the sidebar and the docs."""
        text = (
            "Input vector = "
            + str(self.piece_plane_size)
            + " piece-plane numbers (12 piece types x 64 squares) + "
            + str(self.extra_feature_size)
            + " extra numbers (turn, castling, en-passant, 50-move clock, game phase) = "
            + str(self.input_size)
            + " numbers total."
        )
        return text
