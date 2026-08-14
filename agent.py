"""
agent.py
========
The LLM agent that ties everything together.

WHAT AN "AGENT" MEANS HERE
--------------------------
The language model is not asked to play chess from memory. It is given four
tools and it decides, on its own, which ones to call and in what order. The
loop is:

    1. We send the question plus the list of tools to Claude.
    2. Claude either answers, or asks to use a tool.
    3. If it asked for a tool, we run that tool ourselves and send the result back.
    4. Repeat until Claude gives a final answer.

That loop is written out explicitly in ChessCoachAgent.ask() so you can read
exactly what happens. We deliberately do NOT use the SDK's automatic tool
runner, because that hides the loop behind decorators - and seeing the loop is
the whole point of this project.

THE FOUR TOOLS
--------------
    get_game_state        - current FEN, turn, move history, legal move count
    evaluate_position     - one OpenCL neural network score
    rank_candidate_moves  - every legal move scored in one GPU batch
    search_chess_theory   - RAG lookup over the opening / games library
"""

import json

import parameters


class ToolBox:
    """
    Holds the four tools: their descriptions for Claude, and the Python code
    that actually runs them.

    Keeping this separate from the agent means you can add a tool by editing
    one class, and you can test the tools without calling the API at all.
    """

    def __init__(self, engine, move_ranker, rag_store, game):
        self.engine = engine
        self.move_ranker = move_ranker
        self.rag_store = rag_store
        self.game = game
        self.call_log = []

    # -- what Claude sees -------------------------------------------------

    def get_tool_definitions(self):
        """
        The JSON schema list that gets sent to the API.
        The descriptions matter a lot: this is how Claude decides what to call.
        """
        return [
            {
                "name": "get_game_state",
                "description": (
                    "Get the current state of the game being played: the FEN string, "
                    "whose turn it is, the move number, the moves played so far in "
                    "algebraic notation, how many legal moves exist, and whether the "
                    "game is over. Call this first whenever the user asks about "
                    "'this position', 'my move', or 'the game'."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            },
            {
                "name": "evaluate_position",
                "description": (
                    "Score a single chess position with the OpenCL-accelerated neural "
                    "network. Returns a number in centipawns from White's point of "
                    "view: +100 means White is about a pawn better, -250 means Black "
                    "is clearly better, 0 means balanced. Use this to answer 'who is "
                    "better' or to compare two specific positions."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "fen": {
                            "type": "string",
                            "description": (
                                "The position in FEN notation. Leave this out to score "
                                "the current game position."
                            ),
                        }
                    },
                    "required": [],
                },
            },
            {
                "name": "rank_candidate_moves",
                "description": (
                    "Score every legal move in a position and return the best ones, "
                    "sorted best-first for the side to move. For each candidate move "
                    "the search also looks at every reply the opponent has and assumes "
                    "they play their best one, so a move that hangs a piece is scored "
                    "as the loss it really is. All the resulting positions are "
                    "evaluated together in a single parallel batch on the OpenCL "
                    "device. Use this for 'what should I play', 'what are my options', "
                    "or to check whether a move the user played was the best available."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "fen": {
                            "type": "string",
                            "description": (
                                "The position in FEN notation. Leave this out to use "
                                "the current game position."
                            ),
                        },
                        "how_many": {
                            "type": "integer",
                            "description": (
                                "How many top moves to return. Default is "
                                + str(parameters.CHESS_TOP_MOVES_TO_REPORT)
                                + "."
                            ),
                        },
                    },
                    "required": [],
                },
            },
            {
                "name": "search_chess_theory",
                "description": (
                    "Search a reference library of opening theory, strategic "
                    "principles, and annotated historical games. Returns the most "
                    "relevant passages with their source. Use this to name an "
                    "opening, explain a typical plan, or find a historical example. "
                    "Search with descriptive words such as 'Sicilian Najdorf "
                    "queenside counterplay' rather than with a FEN string."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "What to look for, in plain words.",
                        },
                        "how_many": {
                            "type": "integer",
                            "description": (
                                "How many passages to return. Default is "
                                + str(parameters.RAG_TOP_K) + "."
                            ),
                        },
                    },
                    "required": ["query"],
                },
            },
        ]

    # -- running the tools ------------------------------------------------

    def run_tool(self, tool_name, tool_input):
        """
        Run one tool and give back a string for Claude to read.
        Any failure is turned into a readable message rather than a crash,
        so the agent can recover instead of the whole app falling over.
        """
        if parameters.LOG_TOOL_CALLS:
            self.call_log.append({"tool": tool_name, "input": tool_input})

        try:
            if tool_name == "get_game_state":
                return self.tool_get_game_state()
            if tool_name == "evaluate_position":
                return self.tool_evaluate_position(tool_input)
            if tool_name == "rank_candidate_moves":
                return self.tool_rank_candidate_moves(tool_input)
            if tool_name == "search_chess_theory":
                return self.tool_search_chess_theory(tool_input)
            return "Error: there is no tool called '" + str(tool_name) + "'."
        except Exception as problem:
            return "The tool failed: " + str(problem)

    def tool_get_game_state(self):
        answer = {
            "fen": self.game.get_fen(),
            "side_to_move": self.game.get_side_to_move(),
            "move_number": self.game.get_move_number(),
            "moves_played": self.game.get_history_as_text(),
            "last_move": self.game.get_last_move_in_san(),
            "number_of_legal_moves": self.game.count_legal_moves(),
            "status": self.game.get_status_text(),
            "game_is_over": self.game.is_game_over(),
        }
        return json.dumps(answer, indent=2)

    def tool_evaluate_position(self, tool_input):
        fen = tool_input.get("fen")
        if fen is None or str(fen).strip() == "":
            fen = self.game.get_fen()

        score = self.engine.evaluate_fen(fen)
        answer = {
            "fen": fen,
            "score_centipawns": round(score, 1),
            "score_in_pawns": round(score / 100.0, 2),
            "reading": self.describe_score_in_words(score),
            "computed_by": self.engine.backend_name,
        }
        return json.dumps(answer, indent=2)

    def tool_rank_candidate_moves(self, tool_input):
        fen = tool_input.get("fen")
        if fen is None or str(fen).strip() == "":
            fen = self.game.get_fen()

        how_many = tool_input.get("how_many")
        if how_many is None:
            how_many = parameters.CHESS_TOP_MOVES_TO_REPORT

        all_moves = self.move_ranker.rank_all_legal_moves(fen)
        best_few = all_moves[:how_many]

        simplified = []
        for record in best_few:
            simplified.append(
                {
                    "move": record["san"],
                    "uci": record["uci"],
                    "score_centipawns": round(record["score"], 1),
                }
            )

        answer = {
            "fen": fen,
            "total_legal_moves_evaluated": len(all_moves),
            "search_depth": parameters.CHESS_SEARCH_DEPTH,
            "evaluated_as_one_batch_on": self.engine.backend_name,
            "best_moves": simplified,
            "note": (
                "Scores are centipawns from White's point of view, after the "
                "opponent's best reply."
            ),
        }
        return json.dumps(answer, indent=2)

    def tool_search_chess_theory(self, tool_input):
        query = tool_input.get("query", "")
        how_many = tool_input.get("how_many")
        if how_many is None:
            how_many = parameters.RAG_TOP_K

        hits = self.rag_store.search(query, how_many)
        if len(hits) == 0:
            return (
                "No passages in the library matched '" + str(query) + "'. "
                "Try different words, or answer from your own chess knowledge and "
                "say that the library had nothing on this."
            )

        answer = {"query": query, "passages": hits}
        return json.dumps(answer, indent=2)

    def describe_score_in_words(self, score):
        """Turn a centipawn number into something a human reads quickly."""
        size = abs(score)
        if size < 30:
            return "roughly equal"

        if score > 0:
            who = "White"
        else:
            who = "Black"

        if size < 90:
            return who + " is slightly better"
        if size < 250:
            return who + " is clearly better"
        if size < 600:
            return who + " has a winning advantage"
        return who + " is completely winning"

    def clear_log(self):
        self.call_log = []


class ChessCoachAgent:
    """
    The agent. Owns the conversation with Claude and the tool-calling loop.
    """

    def __init__(self, engine, move_ranker, rag_store, game):
        self.toolbox = ToolBox(engine, move_ranker, rag_store, game)
        self.conversation = []          # the running message list sent to the API
        self.client = None
        self.is_ready = False
        self.last_error_message = ""

    # -- start-up ---------------------------------------------------------

    def start(self):
        """
        Create the Anthropic client. Returns True if an API key was available
        and the SDK imported cleanly.
        """
        if not parameters.llm_api_key_is_set():
            self.last_error_message = (
                "No API key. Set the environment variable "
                + parameters.LLM_API_KEY_ENV_VAR + "."
            )
            return False

        try:
            import anthropic
        except ImportError as problem:
            self.last_error_message = "The anthropic package is not installed: " + str(problem)
            return False

        try:
            self.client = anthropic.Anthropic(
                api_key=parameters.LLM_API_KEY,
                timeout=parameters.LLM_REQUEST_TIMEOUT_SECONDS,
            )
        except Exception as problem:
            self.last_error_message = str(problem)
            return False

        self.is_ready = True
        return True

    # -- the main entry point ---------------------------------------------

    def ask(self, user_question):
        """
        Ask the coach a question.

        Returns a dictionary:
            {
              "ok": True/False,
              "answer": "the text to show the user",
              "tool_calls": [ {"tool": ..., "input": ...}, ... ],
              "rounds": how many times we went round the loop
            }
        """
        if not self.is_ready:
            return {
                "ok": False,
                "answer": "The agent is not ready. " + self.last_error_message,
                "tool_calls": [],
                "rounds": 0,
            }

        self.toolbox.clear_log()
        self.conversation.append({"role": "user", "content": user_question})
        self.trim_conversation_if_too_long()

        tools = self.toolbox.get_tool_definitions()
        rounds_used = 0

        # ---- THE TOOL-CALLING LOOP -------------------------------------
        while rounds_used < parameters.LLM_MAX_TOOL_ROUNDS:
            rounds_used = rounds_used + 1

            try:
                response = self.send_one_request(tools)
            except Exception as problem:
                return {
                    "ok": False,
                    "answer": "The API call failed: " + str(problem),
                    "tool_calls": self.toolbox.call_log,
                    "rounds": rounds_used,
                }

            # Claude may decline a request for safety reasons. Check this
            # BEFORE reading the content, because content can be empty.
            if response.stop_reason == "refusal":
                return {
                    "ok": False,
                    "answer": "The model declined to answer that request.",
                    "tool_calls": self.toolbox.call_log,
                    "rounds": rounds_used,
                }

            # Whatever came back goes into the history exactly as received.
            self.conversation.append({"role": "assistant", "content": response.content})

            if response.stop_reason != "tool_use":
                # No tool wanted. This is the final answer.
                return {
                    "ok": True,
                    "answer": self.pull_text_out_of(response.content),
                    "tool_calls": list(self.toolbox.call_log),
                    "rounds": rounds_used,
                }

            # Claude asked for one or more tools. Run them all, then send
            # every result back in a SINGLE user message.
            tool_result_blocks = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                result_text = self.toolbox.run_tool(block.name, block.input)
                tool_result_blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result_text,
                    }
                )

            self.conversation.append({"role": "user", "content": tool_result_blocks})

        # We fell out of the loop without a final answer.
        return {
            "ok": False,
            "answer": (
                "The agent used all "
                + str(parameters.LLM_MAX_TOOL_ROUNDS)
                + " tool rounds without finishing. Try a narrower question."
            ),
            "tool_calls": list(self.toolbox.call_log),
            "rounds": rounds_used,
        }

    # -- the pieces the loop uses -----------------------------------------

    def send_one_request(self, tools):
        """One call to the Messages API. Every setting comes from parameters.py."""
        return self.client.messages.create(
            model=parameters.LLM_MODEL_NAME,
            max_tokens=parameters.LLM_MAX_TOKENS,
            system=parameters.LLM_SYSTEM_PROMPT,
            output_config={"effort": parameters.LLM_EFFORT},
            tools=tools,
            messages=self.conversation,
        )

    def pull_text_out_of(self, content_blocks):
        """
        A response is a list of blocks (text, thinking, tool_use, ...).
        Collect the text ones and join them.
        """
        pieces = []
        for block in content_blocks:
            if block.type == "text":
                pieces.append(block.text)
        joined = "\n\n".join(pieces).strip()
        if joined == "":
            return "(The model returned no text.)"
        return joined

    def trim_conversation_if_too_long(self):
        """
        Keep only the most recent turns so the request does not grow forever.
        We always cut at a 'user' message so the history stays valid.
        """
        limit = parameters.LLM_CONVERSATION_MEMORY_TURNS * 2
        if len(self.conversation) <= limit:
            return

        cut_from = len(self.conversation) - limit
        while cut_from < len(self.conversation):
            if self.conversation[cut_from]["role"] == "user":
                break
            cut_from = cut_from + 1

        self.conversation = self.conversation[cut_from:]

    def reset_conversation(self):
        """Forget the chat history. The chess game itself is not affected."""
        self.conversation = []
        self.toolbox.clear_log()

    def describe(self):
        if not self.is_ready:
            return "Agent not ready: " + self.last_error_message
        return (
            "model " + parameters.LLM_MODEL_NAME
            + " | effort " + parameters.LLM_EFFORT
            + " | 4 tools | max " + str(parameters.LLM_MAX_TOOL_ROUNDS) + " tool rounds"
        )
