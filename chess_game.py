"""
chess_game.py
=============
Everything about the chess board itself.

Two classes live here:

    ChessGame   - holds one game. Knows the position, the legal moves, the
                  history, and whether the game is over.

    MoveRanker  - given a ChessGame and an engine, scores every legal move
                  and sorts them best-first. This is the class that makes
                  the OpenCL batch evaluation worth having.

Neither class knows anything about the LLM or the web page. They are pure
chess.
"""

import chess
import chess.svg

import parameters


class ChessGame:
    """One chess game, played from the starting position."""

    def __init__(self):
        self.board = chess.Board(parameters.CHESS_START_FEN)
        self.moves_played_in_san = []

    # -- resetting and loading -------------------------------------------

    def reset(self):
        """Start a brand new game."""
        self.board = chess.Board(parameters.CHESS_START_FEN)
        self.moves_played_in_san = []

    def load_position(self, fen_string):
        """
        Jump straight to a position. Returns True if the FEN was valid.
        The move history is cleared because we no longer know how we got here.
        """
        try:
            new_board = chess.Board(fen_string)
        except ValueError:
            return False
        self.board = new_board
        self.moves_played_in_san = []
        return True

    # -- reading the position --------------------------------------------

    def get_fen(self):
        return self.board.fen()

    def get_side_to_move(self):
        if self.board.turn == chess.WHITE:
            return "White"
        return "Black"

    def get_move_number(self):
        return self.board.fullmove_number

    def get_legal_moves_in_uci(self):
        """Legal moves written like 'e2e4' or 'e7e8q'."""
        return [move.uci() for move in self.board.legal_moves]

    def get_legal_moves_in_san(self):
        """Legal moves written the way a chess book writes them: 'Nf3', 'exd5'."""
        return [self.board.san(move) for move in self.board.legal_moves]

    def count_legal_moves(self):
        return self.board.legal_moves.count()

    def get_history_as_text(self):
        """The whole game so far, e.g. '1. e4 e5 2. Nf3 Nc6'."""
        if len(self.moves_played_in_san) == 0:
            return "(no moves played yet)"

        pieces_of_text = []
        move_number = 1
        index = 0
        while index < len(self.moves_played_in_san):
            white_move = self.moves_played_in_san[index]
            if index + 1 < len(self.moves_played_in_san):
                black_move = self.moves_played_in_san[index + 1]
                pieces_of_text.append(
                    str(move_number) + ". " + white_move + " " + black_move
                )
            else:
                pieces_of_text.append(str(move_number) + ". " + white_move)
            move_number = move_number + 1
            index = index + 2

        return " ".join(pieces_of_text)

    def get_last_move_in_san(self):
        if len(self.moves_played_in_san) == 0:
            return None
        return self.moves_played_in_san[-1]

    # -- playing moves ----------------------------------------------------

    def try_to_play_move(self, move_text):
        """
        Play a move written either as SAN ('Nf3') or as UCI ('g1f3').

        Returns a small dictionary:
            {"ok": True,  "san": "Nf3", "uci": "g1f3", "message": "..."}
            {"ok": False, "san": None,  "uci": None,   "message": "why it failed"}
        """
        cleaned = move_text.strip()
        if cleaned == "":
            return self.make_failure_result("You did not type a move.")

        move = self.understand_move_text(cleaned)
        if move is None:
            return self.make_failure_result(
                "'" + cleaned + "' is not a legal move in this position."
            )

        san_text = self.board.san(move)
        uci_text = move.uci()
        self.board.push(move)
        self.moves_played_in_san.append(san_text)

        return {
            "ok": True,
            "san": san_text,
            "uci": uci_text,
            "message": "Played " + san_text + ".",
        }

    def understand_move_text(self, move_text):
        """
        Work out which legal move the user meant. Tries SAN first, then UCI.
        Returns a chess.Move, or None if nothing matched.
        """
        try:
            return self.board.parse_san(move_text)
        except ValueError:
            pass

        try:
            candidate = chess.Move.from_uci(move_text.lower())
        except ValueError:
            return None

        if candidate in self.board.legal_moves:
            return candidate
        return None

    def take_back_last_move(self):
        """Undo one move. Returns True if there was something to undo."""
        if len(self.board.move_stack) == 0:
            return False
        self.board.pop()
        if len(self.moves_played_in_san) > 0:
            self.moves_played_in_san.pop()
        return True

    def make_failure_result(self, message):
        return {"ok": False, "san": None, "uci": None, "message": message}

    # -- game over checks -------------------------------------------------

    def is_game_over(self):
        return self.board.is_game_over()

    def get_status_text(self):
        """A short sentence describing the state of the game."""
        if self.board.is_checkmate():
            if self.board.turn == chess.WHITE:
                return "Checkmate. Black wins."
            return "Checkmate. White wins."
        if self.board.is_stalemate():
            return "Stalemate. The game is a draw."
        if self.board.is_insufficient_material():
            return "Draw: neither side has enough material to mate."
        if self.board.can_claim_fifty_moves():
            return "Draw can be claimed under the fifty-move rule."
        if self.board.can_claim_threefold_repetition():
            return "Draw can be claimed by threefold repetition."
        if self.board.is_check():
            return self.get_side_to_move() + " is in check."
        return self.get_side_to_move() + " to move."

    # -- drawing ----------------------------------------------------------

    def get_board_as_svg(self):
        """
        An SVG picture of the position, with the last move highlighted.
        The web page drops this straight into the HTML.
        """
        last_move = None
        if len(self.board.move_stack) > 0:
            last_move = self.board.move_stack[-1]

        check_square = None
        if self.board.is_check():
            check_square = self.board.king(self.board.turn)

        return chess.svg.board(
            board=self.board,
            size=parameters.CHESS_BOARD_IMAGE_SIZE,
            lastmove=last_move,
            check=check_square,
        )


class MoveRanker:
    """
    Scores every legal move using the evaluation engine.

    THIS IS THE PART THAT USES THE GPU PROPERLY.
    Instead of asking the engine 30 separate questions, we build all 30
    resulting positions first and send them to the device as a single batch.
    """

    def __init__(self, engine):
        self.engine = engine

    def rank_all_legal_moves(self, fen_string):
        """
        Score every legal move and return them best-first.

        Returns a list of dictionaries:
            {"san": "Nf3", "uci": "g1f3", "score": 25.0, "resulting_fen": "..."}

        'score' is always in centipawns from WHITE's point of view.
        The sort order flips depending on whose turn it is, so the first entry
        is always the best move for the side that is to move.

        Which search depth gets used is decided in parameters.py.
        """
        if parameters.CHESS_SEARCH_DEPTH >= 2:
            leaf_count = self.count_leaf_positions(fen_string)
            if leaf_count <= parameters.CHESS_MAX_LEAF_POSITIONS:
                return self.rank_looking_at_the_reply(fen_string)
            # Too many positions - fall back so the page stays responsive.

        return self.rank_without_looking_at_the_reply(fen_string)

    def count_leaf_positions(self, fen_string):
        """
        How many positions a depth-2 search would have to evaluate.
        We check this before starting so we never freeze the web page.
        """
        board = chess.Board(fen_string)
        total = 0
        for move in board.legal_moves:
            board.push(move)
            total = total + board.legal_moves.count()
            board.pop()
        return total

    # -- depth 2 : the one that catches blunders --------------------------

    def rank_looking_at_the_reply(self, fen_string):
        """
        For every move I could play, look at every reply my opponent has and
        assume they choose the best one for themselves. My move is then worth
        whatever that reply leaves on the board.

        This is what stops the coach recommending a move that hangs a queen.

        WHY THIS IS THE RIGHT JOB FOR OPENCL
        ------------------------------------
        A typical middlegame has about 35 moves, each with about 35 replies,
        so roughly 1,200 positions have to be scored to answer one question.
        We build all 1,200 first and hand them to the device in one go, rather
        than making 1,200 separate round trips.
        """
        board = chess.Board(fen_string)
        side_to_move_is_white = (board.turn == chess.WHITE)

        my_moves = list(board.legal_moves)
        if len(my_moves) == 0:
            return []

        move_records = []
        all_leaf_fens = []          # every position we need scored, flattened

        for my_move in my_moves:
            san_text = board.san(my_move)
            board.push(my_move)

            record = {
                "san": san_text,
                "uci": my_move.uci(),
                "resulting_fen": board.fen(),
                "forced_score": self.score_if_game_ended(board),
                "leaf_first_index": len(all_leaf_fens),
                "leaf_count": 0,
                "forced_leaf_scores": [],
            }

            # Only look at replies if the game did not just end.
            if record["forced_score"] is None:
                for reply in list(board.legal_moves):
                    board.push(reply)
                    forced = self.score_if_game_ended(board)
                    record["forced_leaf_scores"].append(forced)
                    all_leaf_fens.append(board.fen())
                    board.pop()
                record["leaf_count"] = len(record["forced_leaf_scores"])

            board.pop()
            move_records.append(record)

        # ONE call to the engine for every leaf position in the whole search.
        if len(all_leaf_fens) > 0:
            leaf_scores = self.engine.evaluate_many_fens(all_leaf_fens)
        else:
            leaf_scores = []

        # Work out what each of my moves is actually worth.
        for record in move_records:
            record["score"] = self.work_out_move_value(
                record, leaf_scores, side_to_move_is_white
            )
            del record["forced_score"]
            del record["leaf_first_index"]
            del record["leaf_count"]
            del record["forced_leaf_scores"]

        move_records.sort(key=self.get_score_from_record, reverse=side_to_move_is_white)
        return move_records

    def work_out_move_value(self, record, leaf_scores, side_to_move_is_white):
        """
        Take the best reply for the OPPONENT and return the score it leads to.
        Scores are from White's point of view, so:
            if I am White, my opponent picks the SMALLEST score
            if I am Black, my opponent picks the LARGEST score
        """
        # The game ended immediately after my move - no replies to consider.
        if record["forced_score"] is not None:
            return record["forced_score"]

        # My move left the opponent with no legal moves at all. That is
        # checkmate or stalemate and score_if_game_ended already caught it,
        # but we guard anyway rather than crash on an empty list.
        if record["leaf_count"] == 0:
            return 0.0

        best_reply_score = None
        for offset in range(record["leaf_count"]):
            forced = record["forced_leaf_scores"][offset]
            if forced is not None:
                this_score = forced
            else:
                this_score = leaf_scores[record["leaf_first_index"] + offset]

            if best_reply_score is None:
                best_reply_score = this_score
            elif side_to_move_is_white:
                # I am White, so my opponent wants the score as low as possible.
                if this_score < best_reply_score:
                    best_reply_score = this_score
            else:
                # I am Black, so my opponent wants the score as high as possible.
                if this_score > best_reply_score:
                    best_reply_score = this_score

        return best_reply_score

    # -- depth 1 : the simple version -------------------------------------

    def rank_without_looking_at_the_reply(self, fen_string):
        """
        Score the position straight after each of my moves and nothing more.
        Fast, but blind to the opponent's answer. Used only when a depth-2
        search would be too large.
        """
        board = chess.Board(fen_string)
        side_to_move_is_white = (board.turn == chess.WHITE)

        legal_moves = list(board.legal_moves)
        if len(legal_moves) == 0:
            return []

        # Step 1: build every position that could result from a legal move.
        move_records = []
        resulting_fens = []

        for move in legal_moves:
            san_text = board.san(move)
            board.push(move)
            resulting_fen = board.fen()
            terminal_score = self.score_if_game_ended(board)
            board.pop()

            move_records.append(
                {
                    "san": san_text,
                    "uci": move.uci(),
                    "resulting_fen": resulting_fen,
                    "forced_score": terminal_score,
                }
            )
            resulting_fens.append(resulting_fen)

        # Step 2: one batched call to the engine for all of them.
        engine_scores = self.engine.evaluate_many_fens(resulting_fens)

        # Step 3: use the forced score where the game actually ends,
        # otherwise use what the network said.
        for index in range(len(move_records)):
            record = move_records[index]
            if record["forced_score"] is not None:
                record["score"] = record["forced_score"]
            else:
                record["score"] = engine_scores[index]
            del record["forced_score"]

        # Step 4: sort so the best move for the side to move comes first.
        move_records.sort(key=self.get_score_from_record, reverse=side_to_move_is_white)

        return move_records

    def get_score_from_record(self, record):
        return record["score"]

    def score_if_game_ended(self, board):
        """
        If this position is checkmate or a dead draw, return the fixed score
        for it. Otherwise return None so the network gets used instead.
        """
        if board.is_checkmate():
            # It is 'board.turn' to move and they are mated, so they lost.
            if board.turn == chess.WHITE:
                return -float(parameters.CHESS_MATE_SCORE)
            return float(parameters.CHESS_MATE_SCORE)

        if board.is_stalemate() or board.is_insufficient_material():
            return float(parameters.CHESS_DRAW_SCORE)

        return None

    def get_top_moves(self, fen_string, how_many=None):
        """The best few moves only. Uses the number set in parameters.py."""
        if how_many is None:
            how_many = parameters.CHESS_TOP_MOVES_TO_REPORT
        everything = self.rank_all_legal_moves(fen_string)
        return everything[:how_many]

    def classify_move_quality(self, score_of_best_move, score_of_played_move,
                              the_mover_was_white):
        """
        Compare a move against the best available move and give it a label.
        Thresholds come from parameters.py.
        """
        if the_mover_was_white:
            loss = score_of_best_move - score_of_played_move
        else:
            loss = score_of_played_move - score_of_best_move

        if loss < 0:
            loss = 0.0

        if loss >= parameters.CHESS_BLUNDER_THRESHOLD:
            return "blunder"
        if loss >= parameters.CHESS_MISTAKE_THRESHOLD:
            return "mistake"
        if loss >= parameters.CHESS_INACCURACY_THRESHOLD:
            return "inaccuracy"
        return "good move"
