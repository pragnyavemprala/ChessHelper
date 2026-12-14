from datetime import datetime
import time

import chess
import streamlit as st

from coach import ANALYSIS_EXECUTOR, analyze_move_task, generate_turn_coaching_bundle
from config import OPENINGS, TIME_CONTROLS, default_puzzle_stats
from engine import execute_ai_move, get_ranked_move_options

POSITIVE_VERDICTS = ("[GOOD]", "[BEST]", "[EXCELLENT]", "[GREAT]")
NEGATIVE_VERDICTS = ("[BLUNDER]", "[INACCURACY]", "[MISTAKE]")

def init_chat_history():
    """Initializes persistent chat history and archive containers."""
    if "archived_chats" not in st.session_state:
        st.session_state.archived_chats = []
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Welcome! Pick one of the 5 candidate opening moves below the board or type your move to begin. What is your first move?",
            }
        ]

def init_session_state():
    """Initializes each session state key independently to survive hot-reloads."""
    if "app_mode" not in st.session_state:
        st.session_state.app_mode = "Play Game"
    if "board" not in st.session_state:
        st.session_state.board = chess.Board()
    if "move_history" not in st.session_state:
        st.session_state.move_history = []
    if "coach_text" not in st.session_state:
        st.session_state.coach_text = "Welcome! Select an opening or pick one of the 5 candidate moves below the board."
    if "player_name" not in st.session_state:
        st.session_state.player_name = ""
    if "loaded_puzzle_player" not in st.session_state:
        st.session_state.loaded_puzzle_player = ""
    if "game_saved" not in st.session_state:
        st.session_state.game_saved = False
    if "is_analyzing" not in st.session_state:
        st.session_state.is_analyzing = False
    if "takeback_used" not in st.session_state:
        st.session_state.takeback_used = False
    if "player_color" not in st.session_state:
        st.session_state.player_color = chess.WHITE
    if "selected_opening" not in st.session_state:
        st.session_state.selected_opening = "Free Play (Standard Start)"
    if "time_control_key" not in st.session_state:
        st.session_state.time_control_key = "Classical (25+5)"
    if "white_time" not in st.session_state or "black_time" not in st.session_state:
        base_time, _ = TIME_CONTROLS[st.session_state.time_control_key]
        st.session_state.white_time = base_time
        st.session_state.black_time = base_time
    if "last_move_time" not in st.session_state:
        st.session_state.last_move_time = time.time()
    if "options_fen" not in st.session_state:
        st.session_state.options_fen = None
    if "current_ranked_options" not in st.session_state:
        st.session_state.current_ranked_options = []
    if "current_shuffled_options" not in st.session_state:
        st.session_state.current_shuffled_options = []
    if "last_options_feedback" not in st.session_state:
        st.session_state.last_options_feedback = ""
    if "best_move_streak" not in st.session_state:
        st.session_state.best_move_streak = 0
    if "last_was_best_move" not in st.session_state:
        st.session_state.last_was_best_move = False
    if "last_picked_rank_label" not in st.session_state:
        st.session_state.last_picked_rank_label = "—"
    if "total_player_moves" not in st.session_state:
        st.session_state.total_player_moves = 0
    if "total_best_moves" not in st.session_state:
        st.session_state.total_best_moves = 0

    # Puzzle mode session state
    if "puzzle_section" not in st.session_state:
        st.session_state.puzzle_section = "Opening"
    if "puzzle_stats" not in st.session_state:
        st.session_state.puzzle_stats = default_puzzle_stats()
    if "current_puzzle" not in st.session_state:
        st.session_state.current_puzzle = None
    if "puzzle_board" not in st.session_state:
        st.session_state.puzzle_board = chess.Board()
    if "puzzle_step" not in st.session_state:
        st.session_state.puzzle_step = 0
    if "puzzle_solved" not in st.session_state:
        st.session_state.puzzle_solved = False
    if "puzzle_counted_attempt" not in st.session_state:
        st.session_state.puzzle_counted_attempt = False
    if "puzzle_failed_attempts" not in st.session_state:
        st.session_state.puzzle_failed_attempts = 0
    if "puzzle_feedback" not in st.session_state:
        st.session_state.puzzle_feedback = ""
    if "puzzle_options_fen" not in st.session_state:
        st.session_state.puzzle_options_fen = None
    if "puzzle_shuffled_options" not in st.session_state:
        st.session_state.puzzle_shuffled_options = []

    init_chat_history()


def reset_game(time_control_name, player_color, skill_level, opening_name="Free Play (Standard Start)"):
    """Archives current chat, sets up chosen opening & color, and prepares top-5 options."""
    if "messages" in st.session_state and len(st.session_state.messages) > 1:
        st.session_state.archived_chats.append(
            {
                "timestamp": datetime.now().strftime("%H:%M"),
                "opening": st.session_state.get("selected_opening", "Game"),
                "messages": list(st.session_state.messages),
            }
        )

    st.session_state.board = chess.Board()
    st.session_state.move_history = []
    st.session_state.game_saved = False
    st.session_state.is_analyzing = False
    st.session_state.takeback_used = False
    st.session_state.selected_opening = opening_name
    st.session_state.time_control_key = time_control_name
    st.session_state.options_fen = None
    st.session_state.current_ranked_options = []
    st.session_state.current_shuffled_options = []
    st.session_state.last_options_feedback = ""
    st.session_state.best_move_streak = 0
    st.session_state.last_was_best_move = False
    st.session_state.last_picked_rank_label = "—"
    st.session_state.total_player_moves = 0
    st.session_state.total_best_moves = 0

    if "analysis_future" in st.session_state:
        del st.session_state["analysis_future"]

    opening_cfg = OPENINGS.get(opening_name, OPENINGS["Free Play (Standard Start)"])
    effective_color = opening_cfg["color"] if opening_cfg["color"] is not None else player_color
    st.session_state.player_color = effective_color

    base_time, _ = TIME_CONTROLS.get(time_control_name, (None, 0))
    st.session_state.white_time = base_time
    st.session_state.black_time = base_time
    st.session_state.last_move_time = time.time()

    for san in opening_cfg["moves"]:
        move = st.session_state.board.parse_san(san)
        st.session_state.board.push(move)
        st.session_state.move_history.append({"san": san, "verdict": "Book"})

    ai_opening_reply = None
    if st.session_state.board.turn != effective_color and not st.session_state.board.is_game_over():
        ai_opening_reply = execute_ai_move(st.session_state.board, skill_level)
        if ai_opening_reply:
            st.session_state.move_history.append({"san": ai_opening_reply, "verdict": "AI"})

    ranked_opts, shuffled_opts = get_ranked_move_options(st.session_state.board, num_options=5)
    st.session_state.options_fen = st.session_state.board.fen()
    st.session_state.current_ranked_options = ranked_opts
    st.session_state.current_shuffled_options = shuffled_opts

    side_label = "White" if effective_color == chess.WHITE else "Black"
    book_seq = " ".join(opening_cfg["moves"])

    if opening_cfg["moves"]:
        intro_msg = (
            f"🎯 **Opening Loaded: {opening_name}** (Playing as **{side_label}**)\n\n"
            f"*{opening_cfg['description']}*\n\n"
            f"Book moves played: `{book_seq}`"
            + (f" — AI followed up with **{ai_opening_reply}**." if ai_opening_reply else ".")
            + "\n\nPick one of the 5 candidate moves below the board or type your own! What is your next move?"
        )
    else:
        intro_msg = (
            f"♟️ **New Game Started as {side_label}**"
            + (f" — AI (White) opened with **{ai_opening_reply}**." if ai_opening_reply else ".")
            + "\n\nChoose from the 5 top candidate moves below the board or enter your move. What is your next move?"
        )

    st.session_state.messages = [{"role": "assistant", "content": intro_msg}]
    st.session_state.coach_text = f"Playing as **{side_label}** ({opening_name}). Pick a move from the 5 options below the board!"
    st.rerun()

def recalculate_accuracy():
    """
    Recalculates `total_best_moves` (used for accuracy %) from player moves.
    Increments only for good/best moves; never increments for [BLUNDER] or [INACCURACY].
    """
    player_moves = [
        m for m in st.session_state.move_history if m.get("verdict") not in ("AI", "Book")
    ]
    st.session_state.total_player_moves = len(player_moves)

    credited = 0
    for m in player_moves:
        verdict_upper = (m.get("verdict") or "").upper()
        if any(neg in verdict_upper for neg in NEGATIVE_VERDICTS):
            continue
        if any(pos in verdict_upper for pos in POSITIVE_VERDICTS) or m.get("is_top_pick"):
            credited += 1

    st.session_state.total_best_moves = credited
    
def process_player_turn(
    move: chess.Move,
    base_time: int | None,
    increment: int,
    current_skill_level: int,
):
    """Executes player move, plays AI reply, and updates ranked options & coaching chat."""
    fen_before = st.session_state.board.fen()
    ranked_snapshot = list(st.session_state.get("current_ranked_options", []))

    if base_time is not None:
        if st.session_state.player_color == chess.WHITE:
            st.session_state.white_time += increment
        else:
            st.session_state.black_time += increment

    san_move = st.session_state.board.san(move)

    matched_rank = next(
        (opt["rank"] for opt in ranked_snapshot if opt["san"] == san_move),
        None,
    )
    ordinals = {
        1: "1st Best",
        2: "2nd Best",
        3: "3rd Best",
        4: "4th Best",
        5: "5th Best",
    }

    st.session_state.total_player_moves += 1
    if matched_rank == 1:
        st.session_state.total_best_moves += 1
        st.session_state.best_move_streak += 1
        st.session_state.last_was_best_move = True
        st.session_state.last_picked_rank_label = "1st Best"
    else:
        st.session_state.best_move_streak = 0
        st.session_state.last_was_best_move = False
        st.session_state.last_picked_rank_label = (
            ordinals.get(matched_rank, f"#{matched_rank} Best")
            if matched_rank is not None
            else "Outside Top 5"
        )
        
    st.session_state.board.push(move)
    st.session_state.move_history.append({"san": san_move, "verdict": "Analyzing...", "is_top_pick": matched_rank == 1,})
    recalculate_accuracy()

    st.session_state.options_fen = None
    st.session_state.current_ranked_options = []
    st.session_state.current_shuffled_options = []

    ai_san = None
    if not st.session_state.board.is_game_over():
        ai_san = execute_ai_move(st.session_state.board, current_skill_level)
        if ai_san:
            st.session_state.move_history.append({"san": ai_san, "verdict": "AI"})

    options_feedback, guided_reply = generate_turn_coaching_bundle(
        fen_before_move=fen_before,
        board_after=st.session_state.board,
        move_history=st.session_state.move_history,
        ranked_options=ranked_snapshot,
        chosen_san=san_move,
        ai_san=ai_san,
        player_color=st.session_state.player_color,
        opening_name=st.session_state.selected_opening,
    )
    st.session_state.last_options_feedback = options_feedback

    st.session_state.is_analyzing = True
    st.session_state.analysis_future = ANALYSIS_EXECUTOR.submit(
        analyze_move_task, list(st.session_state.move_history)
    )

    move_log = f"Played **{san_move}**" + (f" (AI replied **{ai_san}**)" if ai_san else "")
    st.session_state.messages.append({"role": "user", "content": move_log})
    st.session_state.messages.append({"role": "assistant", "content": guided_reply})
    
def execute_takeback(player_color):
    """Reverts the player's last turn taking side color into account."""
    if st.session_state.takeback_used or not st.session_state.move_history:
        return

    history_len = len(st.session_state.move_history)
    if player_color == chess.WHITE:
        moves_to_pop = 2 if history_len % 2 == 0 else 1
    else:
        moves_to_pop = 2 if history_len % 2 != 0 and history_len > 0 else 0

    if moves_to_pop == 0:
        return

    for _ in range(moves_to_pop):
        if st.session_state.board.move_stack:
            st.session_state.board.pop()
        if st.session_state.move_history:
            st.session_state.move_history.pop()

    st.session_state.is_analyzing = False
    if "analysis_future" in st.session_state:
        st.session_state.analysis_future.cancel()
        del st.session_state["analysis_future"]

    st.session_state.options_fen = None
    st.session_state.current_ranked_options = []
    st.session_state.current_shuffled_options = []
    st.session_state.last_options_feedback = ""
    st.session_state.takeback_used = True
    st.session_state.last_move_time = time.time()
    st.session_state.coach_text = "Takeback used! You have 0 takebacks remaining. Make your new move."
    st.session_state.messages.append(
        {"role": "assistant", "content": "⚠️ Takeback used and position reverted. What is your new move?"}
    )
