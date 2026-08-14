"""
main.py
=======
The web application.

THIS FILE CONTAINS NO CORE LOGIC AND NO HARD-CODED VALUES.
Its only jobs are:
    1. import the modules that do the real work,
    2. start them up once and keep them alive,
    3. draw the page,
    4. pass what the user does to the right module.

Every number, path and piece of text on this page comes from parameters.py.
Every chess rule lives in chess_game.py, every neural network operation in
opencl_engine.py, every retrieval in rag_store.py, and every LLM decision in
agent.py.

Run it with:
    streamlit run main.py
"""

import streamlit as st

import parameters
import opencl_engine
import chess_game
import rag_store
import agent


# ---------------------------------------------------------------------------
# START-UP  (runs once per browser session, not on every click)
# ---------------------------------------------------------------------------

def start_everything():
    """
    Build the four subsystems and park them in Streamlit's session state so
    they survive between page reloads.
    """
    parameters.make_sure_folders_exist()

    if "engine" not in st.session_state:
        engine, message = opencl_engine.build_engine()
        st.session_state.engine = engine
        st.session_state.engine_message = message

    if "game" not in st.session_state:
        st.session_state.game = chess_game.ChessGame()

    if "ranker" not in st.session_state:
        st.session_state.ranker = chess_game.MoveRanker(st.session_state.engine)

    if "rag" not in st.session_state:
        store = rag_store.RagStore()
        store.load()
        st.session_state.rag = store

    if "agent" not in st.session_state:
        coach = agent.ChessCoachAgent(
            engine=st.session_state.engine,
            move_ranker=st.session_state.ranker,
            rag_store=st.session_state.rag,
            game=st.session_state.game,
        )
        coach.start()
        st.session_state.agent = coach

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "status_message" not in st.session_state:
        st.session_state.status_message = ""


# ---------------------------------------------------------------------------
# PAGE SECTIONS
# ---------------------------------------------------------------------------

def draw_sidebar():
    """System information and the controls that reset things."""
    with st.sidebar:
        st.header("System")

        if parameters.APP_SHOW_DEVICE_INFO:
            st.caption("Evaluation engine")
            st.code(st.session_state.engine.describe_device(), language=None)
            st.caption("Network shape")
            st.code(st.session_state.engine.describe_network(), language=None)

        st.caption("Retrieval index")
        st.code(st.session_state.rag.describe(), language=None)

        st.caption("Agent")
        st.code(st.session_state.agent.describe(), language=None)

        if not parameters.llm_api_key_is_set():
            st.warning(
                "No API key found. Set the environment variable "
                + parameters.LLM_API_KEY_ENV_VAR
                + " to enable the coach. The board and the engine still work."
            )

        st.divider()
        st.header("Controls")

        if st.button("New game", width="stretch"):
            st.session_state.game.reset()
            st.session_state.agent.reset_conversation()
            st.session_state.chat_history = []
            st.session_state.status_message = "New game started."
            st.rerun()

        if st.button("Take back a move", width="stretch"):
            if st.session_state.game.take_back_last_move():
                st.session_state.status_message = "Took back the last move."
            else:
                st.session_state.status_message = "There is nothing to take back."
            st.rerun()

        if st.button("Clear the chat", width="stretch"):
            st.session_state.agent.reset_conversation()
            st.session_state.chat_history = []
            st.rerun()

        st.divider()
        with st.expander("Load a position from FEN"):
            typed_fen = st.text_input("FEN", key="fen_input")
            if st.button("Load", width="stretch"):
                if st.session_state.game.load_position(typed_fen):
                    st.session_state.status_message = "Position loaded."
                else:
                    st.session_state.status_message = "That FEN was not valid."
                st.rerun()


def draw_board_column():
    """The board picture, the move box, and the engine's current read."""
    game = st.session_state.game

    st.subheader("Board")

    # The wrapper div is what the stylesheet in parameters.py targets to make
    # the board shrink on a narrow window instead of spilling over its column.
    st.markdown(
        '<div class="chess-board-holder">' + game.get_board_as_svg() + "</div>",
        unsafe_allow_html=True,
    )

    st.caption(game.get_status_text())

    if st.session_state.status_message != "":
        st.info(st.session_state.status_message)

    with st.form("move_form", clear_on_submit=True):
        typed_move = st.text_input(
            "Your move",
            placeholder="e4, Nf3, O-O, or e2e4",
            label_visibility="collapsed",
        )
        move_submitted = st.form_submit_button("Play move", width="stretch")

    if move_submitted:
        handle_move(typed_move)

    draw_engine_readout()


def draw_engine_readout():
    """Live numbers straight from the OpenCL engine, no LLM involved."""
    game = st.session_state.game
    engine = st.session_state.engine
    ranker = st.session_state.ranker

    with st.expander("Engine readout", expanded=True):
        score = engine.evaluate_fen(game.get_fen())
        st.metric(
            label="Evaluation (centipawns, White's point of view)",
            value=round(score, 1),
        )

        if game.is_game_over():
            st.caption("The game is over.")
            return

        leaf_count = ranker.count_leaf_positions(game.get_fen())
        top_moves = ranker.get_top_moves(game.get_fen())

        rows = []
        for record in top_moves:
            rows.append(
                {
                    "Move": record["san"],
                    "Score": round(record["score"], 1),
                }
            )

        st.caption(
            "Top "
            + str(len(rows))
            + " of "
            + str(game.count_legal_moves())
            + " legal moves. Depth "
            + str(parameters.CHESS_SEARCH_DEPTH)
            + ": "
            + str(leaf_count)
            + " positions scored in one batch on "
            + engine.backend_name
        )
        st.dataframe(rows, width="stretch", hide_index=True)


def draw_chat_column():
    """The conversation with the coach."""
    st.subheader("Coach")

    draw_example_picker()

    for entry in st.session_state.chat_history:
        with st.chat_message(entry["role"]):
            st.markdown(entry["text"])
            if entry["role"] == "assistant" and parameters.APP_SHOW_TOOL_TRACE:
                draw_tool_trace(entry.get("tool_calls", []))

    typed_question = st.chat_input("Ask the coach about this position")
    if typed_question:
        handle_question(typed_question)
        st.rerun()


def draw_example_picker():
    """
    A dropdown of ready-made questions.

    This used to be a row of buttons, but a button is only as wide as the
    column it sits in, so five of them side by side squashed every label into
    a single unreadable letter-per-line stack. A dropdown has room for the
    whole sentence, so you can actually read what you are about to ask.
    """
    picked_question = st.selectbox(
        "Example questions",
        options=parameters.APP_EXAMPLE_QUESTIONS,
        index=None,
        placeholder=parameters.APP_EXAMPLE_PLACEHOLDER,
        label_visibility="collapsed",
        key="example_question_choice",
    )

    nothing_picked = (picked_question is None)

    if st.button(
        parameters.APP_EXAMPLE_BUTTON_LABEL,
        width="stretch",
        disabled=nothing_picked,
        key="ask_example_button",
    ):
        handle_question(picked_question)
        st.rerun()


def draw_tool_trace(tool_calls):
    """Show which tools the agent decided to call. This is the pipeline, visible."""
    if len(tool_calls) == 0:
        return
    label = "Agent used " + str(len(tool_calls)) + " tool call(s)"
    with st.expander(label):
        for call in tool_calls:
            st.markdown("**" + call["tool"] + "**")
            st.json(call["input"])


# ---------------------------------------------------------------------------
# WHAT HAPPENS WHEN THE USER DOES SOMETHING
# ---------------------------------------------------------------------------

def handle_move(typed_move):
    """Pass the typed move to the game object and report what it said."""
    result = st.session_state.game.try_to_play_move(typed_move)
    st.session_state.status_message = result["message"]
    st.rerun()


def handle_question(question_text):
    """Pass the question to the agent and store both sides of the exchange."""
    st.session_state.chat_history.append({"role": "user", "text": question_text})

    with st.spinner("The coach is thinking..."):
        result = st.session_state.agent.ask(question_text)

    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "text": result["answer"],
            "tool_calls": result["tool_calls"],
        }
    )


# ---------------------------------------------------------------------------
# THE PAGE ITSELF
# ---------------------------------------------------------------------------

def run_the_app():
    st.set_page_config(
        page_title=parameters.APP_TITLE,
        page_icon=parameters.APP_ICON,
        layout=parameters.APP_LAYOUT,
        initial_sidebar_state=parameters.APP_SIDEBAR_STATE,
    )

    st.markdown(parameters.APP_CUSTOM_CSS, unsafe_allow_html=True)

    start_everything()

    # The sidebar is drawn first. Streamlit places it correctly wherever it is
    # called from, but drawing it up here means a rerun triggered further down
    # the page can never skip it.
    draw_sidebar()

    st.title(parameters.APP_ICON + "  " + parameters.APP_TITLE)
    st.caption(parameters.APP_SUBTITLE)

    board_column, chat_column = st.columns(parameters.APP_COLUMN_WIDTHS)

    with board_column:
        draw_board_column()

    with chat_column:
        draw_chat_column()


if __name__ == "__main__":
    run_the_app()
