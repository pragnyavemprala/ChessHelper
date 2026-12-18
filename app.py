import random
import time

import chess
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
import streamlit as st

from coach import (
    CHAT_MODEL,
    evaluate_candidate_move_with_astra,
    evaluate_puzzle_attempt,
    generate_game_summary,
    load_next_puzzle,
)
from config import CONFIG, OPENINGS, TIME_CONTROLS, default_puzzle_stats
from db import (
    get_player_stats,
    load_puzzle_progress,
    save_game_record,
    save_puzzle_progress,
)
from engine import get_material_and_captures, get_ranked_move_options, parse_player_move, render_board
from state import (
    execute_takeback,
    init_session_state,
    process_player_turn,
    recalculate_accuracy,
    reset_game,
)


def handle_game_completion():
    """Handles end-of-game checks and triggers DynamoDB record write once."""
    base_time, _ = TIME_CONTROLS[st.session_state.time_control_key]
    player_timed_out = base_time is not None and (
        st.session_state.white_time == 0
        if st.session_state.player_color == chess.WHITE
        else st.session_state.black_time == 0
    )
    if not st.session_state.board.is_game_over() and not player_timed_out:
        return

    if player_timed_out:
        status = "AI Won"
        result = "0-1" if st.session_state.player_color == chess.WHITE else "1-0"
    else:
        result = st.session_state.board.result()
        if result == "1-0":
            status = "Player Won" if st.session_state.player_color == chess.WHITE else "AI Won"
        elif result == "0-1":
            status = "AI Won" if st.session_state.player_color == chess.WHITE else "Player Won"
        else:
            status = "Draw"

    st.success(f"Game Over! Result: {result} ({status})")

    if not st.session_state.game_saved:
        analysis_future = st.session_state.get("analysis_future")
        if analysis_future:
            with st.spinner("Finalizing the last move's accuracy..."):
                try:
                    analysis, verdict = analysis_future.result()
                    if analysis is not None:
                        st.session_state.coach_text = analysis
                    if verdict and st.session_state.move_history:
                        for move in reversed(st.session_state.move_history):
                            if move.get("verdict") not in ("AI", "Book"):
                                move["verdict"] = verdict
                                break
                    recalculate_accuracy()
                except Exception:
                    pass
                st.session_state.is_analyzing = False
                del st.session_state["analysis_future"]

        recalculate_accuracy()
        player_moves = st.session_state.total_player_moves
        accurate_moves = st.session_state.total_best_moves
        player_accuracy = accurate_moves / player_moves * 100 if player_moves else 0.0

        with st.spinner("Saving match summary and chat log to DynamoDB..."):
            summary = generate_game_summary(
                st.session_state.move_history, status, st.session_state.messages
            )
            summary += (
                f"\n\nPlayer move accuracy: {player_accuracy:.1f}% "
                f"({accurate_moves}/{player_moves} accurate moves)."
            )
            saved = False
            if st.session_state.player_name:
                saved = save_game_record(
                    st.session_state.player_name,
                    status,
                    st.session_state.move_history,
                    summary,
                    st.session_state.messages,
                    player_accuracy=player_accuracy,
                    accuracy_best_moves=accurate_moves,
                    accuracy_move_count=player_moves,
                )
                if saved:
                    st.toast("Game outcome, accuracy, and chat transcript recorded in DynamoDB!")
            st.session_state.game_saved = True

        if saved:
            st.rerun()


def render_puzzles_mode(section: str):
    """Renders the 3-section AI-generated Chess Puzzles mode."""
    p_stats = st.session_state.puzzle_stats[section]
    sec_acc = (p_stats["correct"] / p_stats["attempted"] * 100) if p_stats["attempted"] else 0.0

    c_m1, c_m2 = st.sidebar.columns(2)
    c_m1.metric("Difficulty", f"Lvl {p_stats['level']}")
    c_m2.metric("Score", f"{p_stats['correct']}/{p_stats['attempted']}", f"{sec_acc:.0f}%")

    st.sidebar.progress(min(1.0, p_stats["streak"] / 2))
    st.sidebar.caption(f"🔥 Streak to Level {p_stats['level'] + 1}: **{p_stats['streak']}/2**")

    if p_stats.get("missed_themes"):
        st.sidebar.warning(
            "🔁 **Focus Themes (Missed):**\n- " + "\n- ".join(p_stats["missed_themes"])
        )

    if st.sidebar.button("🔄 Reset Section Progress", use_container_width=True):
        st.session_state.puzzle_stats[section] = default_puzzle_stats()[section]
        if st.session_state.player_name:
            save_puzzle_progress(st.session_state.player_name, st.session_state.puzzle_stats)
        load_next_puzzle(section)
        st.rerun()

    if st.session_state.current_puzzle is None:
        load_next_puzzle(section)

    puzzle = st.session_state.current_puzzle
    p_board = st.session_state.puzzle_board
    is_black_to_move = chess.Board(puzzle["fen"]).turn == chess.BLACK

    col1, col2 = st.columns([3, 2])
    with col1:
        st.subheader(f"🧩 {section} Puzzle — Level {puzzle['difficulty']}: {puzzle['title']}")
        st.caption(
            f"Theme: **{puzzle['theme']}** | "
            f"Section Score: **{p_stats['correct']} / {p_stats['attempted']}** ({sec_acc:.0f}%) | "
            f"Source: `{puzzle.get('source', 'OpenAI Generated')}`"
        )

        p_error = st.empty()
        st.write(render_board(p_board, flipped=is_black_to_move), unsafe_allow_html=True)

        if not st.session_state.puzzle_solved:
            with st.form(key="puzzle_move_form", clear_on_submit=True):
                p_move_input = st.text_input("Enter Best Move (SAN e.g., Qxf7#, Rd8+, Nc7+):")
                p_submit = st.form_submit_button("Submit Move")

            if p_submit and p_move_input:
                try:
                    move = parse_player_move(p_board, p_move_input)
                    if move in p_board.legal_moves:
                        evaluate_puzzle_attempt(move)
                        st.rerun()
                    else:
                        p_error.error("Illegal move in this puzzle position!")
                except ValueError:
                    p_error.error("Invalid notation! Use SAN (e.g., Nf3, Qxf7+) or UCI.")

            cur_p_fen = p_board.fen()
            if (
                st.session_state.puzzle_options_fen != cur_p_fen
                or not st.session_state.puzzle_shuffled_options
            ):
                _, shuffled_p_opts = get_ranked_move_options(p_board, num_options=5)
                expected_san = puzzle["solution"][st.session_state.puzzle_step]
                if expected_san not in {o["san"] for o in shuffled_p_opts}:
                    sol_move = p_board.parse_san(expected_san)
                    if shuffled_p_opts:
                        shuffled_p_opts[-1] = {
                            "rank": 1,
                            "san": expected_san,
                            "uci": sol_move.uci(),
                            "eval": "Best",
                        }
                    else:
                        shuffled_p_opts = [
                            {"rank": 1, "san": expected_san, "uci": sol_move.uci(), "eval": "Best"}
                        ]
                    random.shuffle(shuffled_p_opts)

                st.session_state.puzzle_options_fen = cur_p_fen
                st.session_state.puzzle_shuffled_options = shuffled_p_opts

            p_opts = st.session_state.puzzle_shuffled_options
            if p_opts:
                st.markdown(f"**🎯 Candidate Moves ({len(p_opts)} choices — shuffled):**")
                p_cols = st.columns(len(p_opts))
                for idx, opt in enumerate(p_opts):
                    if p_cols[idx].button(
                        opt["san"],
                        key=f"puz_btn_{cur_p_fen}_{opt['uci']}",
                        use_container_width=True,
                    ):
                        chosen_m = chess.Move.from_uci(opt["uci"])
                        if chosen_m in p_board.legal_moves:
                            evaluate_puzzle_attempt(chosen_m)
                            st.rerun()

            c_hint, c_skip = st.columns(2)
            if c_hint.button("💡 Show Hint", use_container_width=True):
                st.info(f"**Hint:** {puzzle['hint']}")
            if c_skip.button("✨ Generate New Puzzle", use_container_width=True):
                load_next_puzzle(section)
                st.rerun()
        else:
            if st.button("Next Puzzle ➡️", type="primary", use_container_width=True):
                load_next_puzzle(section)
                st.rerun()

        if st.session_state.puzzle_feedback:
            st.markdown("---")
            if st.session_state.puzzle_solved:
                st.success(st.session_state.puzzle_feedback)
            elif st.session_state.puzzle_failed_attempts > 0:
                st.warning(st.session_state.puzzle_feedback)
            else:
                st.info(st.session_state.puzzle_feedback)

    with col2:
        st.subheader("Puzzle Coach Chat")
        chat_container = st.container(height=420, border=True)
        with chat_container:
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

        if p_query := st.chat_input("Ask Coach Astra for a hint on this puzzle..."):
            st.session_state.messages.append({"role": "user", "content": p_query})
            with st.spinner("Coach Astra is thinking..."):
                reply = evaluate_candidate_move_with_astra(
                    p_board,
                    [],
                    p_query,
                    p_board.turn,
                )
                st.session_state.messages.append({"role": "assistant", "content": reply})
            st.rerun()


def render_play_game_mode():
    """Renders the full game and opening trainer mode."""
    st.sidebar.header("Opening & Game Settings")

    opening_keys = list(OPENINGS.keys())
    current_opening = st.session_state.get("selected_opening", opening_keys[0])
    default_idx = opening_keys.index(current_opening) if current_opening in opening_keys else 0

    selected_opening = st.sidebar.selectbox(
        "Select Opening to Practice:",
        options=opening_keys,
        index=default_idx,
    )
    opening_info = OPENINGS[selected_opening]
    st.sidebar.caption(opening_info["description"])

    if opening_info["color"] is not None:
        st.sidebar.radio(
            "Play as (Set by Opening):",
            options=["White", "Black"],
            index=0 if opening_info["color"] == chess.WHITE else 1,
            horizontal=True,
            disabled=True,
        )
        new_player_color = opening_info["color"]
    else:
        selected_side = st.sidebar.radio(
            "Play as:",
            options=["White", "Black"],
            index=0 if st.session_state.player_color == chess.WHITE else 1,
            horizontal=True,
        )
        new_player_color = chess.WHITE if selected_side == "White" else chess.BLACK

    selected_tc = st.sidebar.selectbox(
        "Time Control",
        options=list(TIME_CONTROLS.keys()),
        index=list(TIME_CONTROLS.keys()).index(st.session_state.time_control_key),
    )

    current_skill_level = st.sidebar.slider(
        "AI Difficulty (Skill Level)",
        min_value=1,
        max_value=20,
        value=5,
        help="1 is easiest, 20 is Grandmaster level.",
    )

    settings_changed = (
        (selected_opening != st.session_state.selected_opening)
        or (new_player_color != st.session_state.player_color)
        or (selected_tc != st.session_state.time_control_key)
    )

    has_player_moved = any(
        m.get("verdict") not in ("Book", "AI") for m in st.session_state.move_history
    )

    if settings_changed and has_player_moved:
        st.sidebar.warning("Click 'New Game' to apply your new opening/settings.")

    col_btn1, col_btn2 = st.sidebar.columns(2)
    can_takeback = (
        not st.session_state.takeback_used
        and has_player_moved
        and not st.session_state.board.is_game_over()
    )
    takeback_label = "↩️ Takeback (1)" if not st.session_state.takeback_used else "↩️ Takeback (0)"

    if col_btn1.button(takeback_label, disabled=not can_takeback, use_container_width=True):
        execute_takeback(st.session_state.player_color)
        st.rerun()

    if col_btn2.button("🔄 New Game", use_container_width=True):
        reset_game(selected_tc, new_player_color, current_skill_level, selected_opening)

    if settings_changed and not has_player_moved:
        reset_game(selected_tc, new_player_color, current_skill_level, selected_opening)

    if (
        len(st.session_state.move_history) == 0
        and st.session_state.player_color == chess.BLACK
        and st.session_state.board.turn == chess.WHITE
    ):
        reset_game(selected_tc, chess.BLACK, current_skill_level, selected_opening)

    # --- Clock Management ---
    base_time, increment = TIME_CONTROLS[st.session_state.time_control_key]
    if base_time is not None and not st.session_state.board.is_game_over():
        elapsed = time.time() - st.session_state.last_move_time
        if st.session_state.board.turn == chess.WHITE:
            st.session_state.white_time = max(0, st.session_state.white_time - elapsed)
        else:
            st.session_state.black_time = max(0, st.session_state.black_time - elapsed)
        st.session_state.last_move_time = time.time()

    # --- Main Layout ---
    mat = get_material_and_captures(st.session_state.board, st.session_state.player_color)
    adv = mat["advantage"]
    if adv > 0:
        material_label = f"+{adv} (You Ahead)"
    elif adv < 0:
        material_label = f"{adv} (AI Ahead)"
    else:
        material_label = "Even (0)"

    total_moves = st.session_state.get("total_player_moves", 0)
    best_moves = st.session_state.get("total_best_moves", 0)
    streak = st.session_state.get("best_move_streak", 0)
    last_rank_text = st.session_state.get("last_picked_rank_label", "—")
    is_best = st.session_state.get("last_was_best_move", False)

    best_pct = (best_moves / total_moves * 100) if total_moves > 0 else 0.0
    star_badge = (
        '<span style="color:#ffd700; text-shadow:0 0 10px #ffae00, 0 0 20px #ff6a00; font-size:1.25rem;">✦ #1 BEST MOVE!</span>'
        if is_best
        else '<span style="color:#d8c39e;">☆ Not #1</span>'
    )

    st.markdown(
        f"""
        <div style="
            border: 2px solid #d4af37;
            border-radius: 12px;
            padding: 12px 18px;
            margin-bottom: 14px;
            background: linear-gradient(135deg, #2b0912 0%, #141829 100%);
            box-shadow: 0 0 14px rgba(212, 175, 55, 0.28);
            color: #f7ebd2;
            font-family: Georgia, 'Times New Roman', serif;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
        ">
            <div><strong>⚡ #1 Streak:</strong> {streak}</div>
            <div>{star_badge}</div>
            <div><strong>Picked:</strong> {last_rank_text}</div>
            <div><strong>⚖️ Advantage:</strong> {material_label}</div>
            <div><strong>✨ Accuracy:</strong> {best_moves}/{total_moves} ({best_pct:.1f}%)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns([3, 2])

    with col1:
        player_time = (
            st.session_state.white_time
            if st.session_state.player_color == chess.WHITE
            else st.session_state.black_time
        )
        game_active = not st.session_state.board.is_game_over() and (
            base_time is None or player_time > 0
        )

        if base_time is not None:
            w_min, w_sec = divmod(int(st.session_state.white_time), 60)
            b_min, b_sec = divmod(int(st.session_state.black_time), 60)
            col_clock1, col_clock2 = st.columns(2)

            if st.session_state.player_color == chess.WHITE:
                col_clock1.metric("⏱️ White (You)", f"{w_min:02d}:{w_sec:02d}")
                #col_clock2.metric("⏱️ Black (AI)", f"{b_min:02d}:{b_sec:02d}")
            else:
                col_clock1.metric("⏱️ Black (You)", f"{b_min:02d}:{b_sec:02d}")
                #col_clock2.metric("⏱️ White (AI)", f"{w_min:02d}:{w_sec:02d}")

            if game_active and player_time < 300:
                if st.button("➕ Add 2 Minutes (+120s)", use_container_width=True):
                    if st.session_state.player_color == chess.WHITE:
                        st.session_state.white_time += 120
                    else:
                        st.session_state.black_time += 120
                    st.success("Added 2 minutes to your clock!")
                    st.rerun()

        error_placeholder = st.empty()
        is_board_flipped = st.session_state.player_color == chess.BLACK
        board_col, captures_col = st.columns([3.2, 1.3])
        with board_col:
            is_board_flipped = st.session_state.player_color == chess.BLACK
            st.write(
                render_board(st.session_state.board, flipped=is_board_flipped),
                unsafe_allow_html=True,
            )

        with captures_col:
            you_taken_html = " ".join(mat["taken_by_player"]) if mat["taken_by_player"] else "<em>None yet</em>"
            ai_taken_html = " ".join(mat["taken_by_ai"]) if mat["taken_by_ai"] else "<em>None yet</em>"
            st.markdown(
                f"""
                <div style="
                    border: 2px solid #d4af37;
                    border-radius: 12px;
                    padding: 14px;
                    background: linear-gradient(180deg, #1b132b 0%, #2a0d16 100%);
                    box-shadow: 0 0 12px rgba(212, 175, 55, 0.22);
                    color: #f7ebd2;
                    font-family: Georgia, 'Times New Roman', serif;
                ">
                    <div style="font-weight:bold; color:#ffd700; border-bottom:1px solid rgba(212,175,55,0.4); padding-bottom:6px; margin-bottom:10px;">
                        🪄 Vanquished Pieces
                    </div>
                    <div style="margin-bottom:12px;">
                        <div style="font-size:0.85rem; color:#e6d5b8; margin-bottom:4px;"><strong>Taken by You</strong></div>
                        <div style="font-size:1.35rem; letter-spacing:2px;">{you_taken_html}</div>
                    </div>
                    <div>
                        <div style="font-size:0.85rem; color:#e6d5b8; margin-bottom:4px;"><strong>Taken by AI</strong></div>
                        <div style="font-size:1.35rem; letter-spacing:2px;">{ai_taken_html}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            accuracy_profile = st.session_state.get("player_accuracy_stats", {})
            game_badges = accuracy_profile.get("accuracy_badge_games", 0)
            badge_levels = accuracy_profile.get("accuracy_badge_levels", 0)
            st.markdown("**✨ Accuracy Badges**")
            if game_badges:
                st.caption(f"🪄 Magic accuracy badge × {game_badges} — one for each game above 50%")
            else:
                st.caption("🪄 Earn a magic accuracy badge by finishing a game above 50%.")
            if badge_levels:
                badges = " · ".join(
                    f"🏅 {level * 5}%" for level in range(1, badge_levels + 1)
                )
                st.markdown(badges)
            else:
                st.caption("Reach each 5% lifetime accuracy milestone to unlock a badge.")

        is_player_turn = st.session_state.board.turn == st.session_state.player_color
        player_timed_out = base_time is not None and player_time == 0

        if game_active and not player_timed_out:
            with st.form(key="chess_move_form", clear_on_submit=True):
                move_input = st.text_input("Enter Move (SAN notation e.g., e4, Nf3, O-O):")
                submit_button = st.form_submit_button("Play Move")

            if submit_button and move_input:
                if not is_player_turn:
                    error_placeholder.warning("Please wait for your turn.")
                else:
                    try:
                        move = parse_player_move(st.session_state.board, move_input)
                        if move in st.session_state.board.legal_moves:
                            with st.spinner("Analyzing move options & AI response..."):
                                process_player_turn(move, base_time, increment, current_skill_level)           
                            st.rerun()
                        else:
                            error_placeholder.error("Illegal move under current board rules!")
                    except ValueError:
                        error_placeholder.error(
                            "Invalid move! Use SAN (e.g., e4, Nf3, O-O) or squares (e1g1)."
                        )

            if is_player_turn:
                current_fen = st.session_state.board.fen()
                if (
                    st.session_state.options_fen != current_fen
                    or not st.session_state.current_shuffled_options
                ):
                    ranked_opts, shuffled_opts = get_ranked_move_options(
                        st.session_state.board, num_options=5
                    )
                    st.session_state.options_fen = current_fen
                    st.session_state.current_ranked_options = ranked_opts
                    st.session_state.current_shuffled_options = shuffled_opts

                shuffled_opts = st.session_state.current_shuffled_options
                side_text = "White" if st.session_state.player_color == chess.WHITE else "Black"
                if shuffled_opts:
                    st.markdown(
                        f"**🎯 Best {side_text} Move Challenge:** Pick one of the top {len(shuffled_opts)} candidate moves *(displayed in random order)*:"
                    )
                    btn_cols = st.columns(len(shuffled_opts))
                    for idx, opt in enumerate(shuffled_opts):
                        if btn_cols[idx].button(
                            opt["san"],
                            key=f"opt_btn_{current_fen}_{opt['uci']}",
                            use_container_width=True,
                        ):
                            chosen_move = chess.Move.from_uci(opt["uci"])
                            if chosen_move in st.session_state.board.legal_moves:
                                with st.spinner(
                                    f"Playing {opt['san']} and ranking all options..."
                                ):
                                    process_player_turn(
                                        chosen_move, base_time, increment, current_skill_level
                                    )
                                st.toast(f"Moves: {st.session_state.total_player_moves}, Streak: {st.session_state.best_move_streak}")
                                st.rerun()

            if st.session_state.last_options_feedback:
                st.markdown("---")
                st.markdown("#### 📊 Last Turn Options Breakdown *(Ranked Best → Next Best)*")
                st.info(st.session_state.last_options_feedback)

        else:
            if player_timed_out:
                st.error("Time out! You lost on time.")
            else:
                st.info("Game Over.")

            if st.session_state.last_options_feedback:
                st.markdown("#### 📊 Final Turn Options Breakdown *(Ranked Best → Next Best)*")
                st.info(st.session_state.last_options_feedback)

    with col2:
        st.subheader("Coach's Corner")

        @st.fragment(run_every=2.0 if st.session_state.is_analyzing else None)
        def render_coach_corner():
            if "analysis_future" in st.session_state and st.session_state.analysis_future.done():
                try:
                    analysis, verdict = st.session_state.analysis_future.result()
                    if analysis is not None:
                        st.session_state.coach_text = analysis
                    if st.session_state.move_history:
                        for i in range(len(st.session_state.move_history) - 1, -1, -1):
                            if st.session_state.move_history[i].get("verdict") not in ("AI", "Book"):
                                st.session_state.move_history[i]["verdict"] = verdict
                                break
                        recalculate_accuracy()
                except Exception:
                    pass
                st.session_state.is_analyzing = False
                del st.session_state["analysis_future"]

            bg_color = "#f0f2f6"
            border_color = "rgba(0,0,0,0.12)"
            if st.session_state.move_history:
                for item in reversed(st.session_state.move_history):
                    if item.get("verdict") not in ("AI", "Book"):
                        latest_verdict = (item.get("verdict") or "").upper()
                        if any(
                            tag in latest_verdict
                            for tag in ("[BEST]", "[EXCELLENT]", "[GREAT]")
                        ):
                            bg_color = "#c3e6cb"
                            border_color = "#1e7e34"
                        elif "[GOOD]" in latest_verdict:
                            bg_color = "#d4edda"
                            border_color = "#28a745"
                        elif "[INACCURACY]" in latest_verdict:
                            bg_color = "#fff3cd"
                            border_color = "#d39e00"
                        elif "[MISTAKE]" in latest_verdict:
                            bg_color = "#ffe5d0"
                            border_color = "#fd7e14"
                        elif "[BLUNDER]" in latest_verdict:
                            bg_color = "#f8d7da"
                            border_color = "#dc3545"
                        break

            analysis_display = st.session_state.coach_text
            if st.session_state.is_analyzing:
                analysis_display += "\n\n*⏳ Grandmaster is reviewing your move in the background...*"

            st.markdown(
                f"""
                <div style="background-color: {bg_color}; padding: 16px; border-radius: 8px; 
                border-left: 5px solid {border_color}; color: #000000; font-size: 15px; line-height: 1.5; margin-bottom: 12px;">
                    {analysis_display.replace(chr(10), '<br>')}
                </div>
                """,
                unsafe_allow_html=True,
            )

        render_coach_corner()

        st.markdown("#### Guided Coaching Chat")
        chat_container = st.container(height=360, border=True)
        with chat_container:
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

        if user_query := st.chat_input("Test a candidate move (e.g., Nf6) or ask for a hint..."):
            st.session_state.messages.append({"role": "user", "content": user_query})
            with st.spinner("Coach Astra is analyzing..."):
                if len(user_query.split()) <= 2:
                    reply = evaluate_candidate_move_with_astra(
                        st.session_state.board,
                        st.session_state.move_history,
                        user_query,
                        st.session_state.player_color,
                    )
                else:
                    guided_system = (
                        f"{CONFIG['coach_prompt']}\n\n"
                        f"Current Opening: {st.session_state.selected_opening}\n"
                        f"Current FEN: {st.session_state.board.fen()}\n"
                        "IMPORTANT: Never reveal the exact best move or destination square. "
                        "Give strategic hints only and end by asking the student for their next move."
                    )
                    chat_history_objs = [
                        HumanMessage(content=m["content"])
                        if m["role"] == "user"
                        else AIMessage(content=m["content"])
                        for m in st.session_state.messages
                    ]
                    response = CHAT_MODEL.invoke(
                        [SystemMessage(content=guided_system)] + chat_history_objs
                    )
                    reply = response.content

                st.session_state.messages.append({"role": "assistant", "content": reply})
            st.rerun()

        if st.session_state.archived_chats:
            with st.expander(f"📜 Previous Game Chats ({len(st.session_state.archived_chats)})"):
                for idx, archive in enumerate(reversed(st.session_state.archived_chats), 1):
                    st.markdown(f"**Game {idx}: {archive['opening']}** *(ended {archive['timestamp']})*")
                    for msg in archive["messages"]:
                        st.caption(f"**{msg['role'].upper()}:** {msg['content']}")
                    st.divider()

        handle_game_completion()

    # --- Sidebar Move History ---
    st.sidebar.markdown("---")
    st.sidebar.subheader("Move History")
    history = st.session_state.move_history
    pairs = []
    for i in range(0, len(history), 2):
        move_num = (i // 2) + 1
        w_data = history[i]
        b_data = history[i + 1] if i + 1 < len(history) else {"san": "...", "verdict": ""}
        pairs.append((move_num, w_data, b_data))

    for m_num, w, b in reversed(pairs):
        w_verdict = (
            f" `{w['verdict']}`" if w.get("verdict") and w["verdict"] != "Analyzing..." else ""
        )
        b_verdict = (
            f" `{b['verdict']}`" if b.get("verdict") and b["verdict"] != "Analyzing..." else ""
        )
        st.sidebar.markdown(f"**{m_num}.** {w['san']}{w_verdict} &nbsp;&nbsp; {b['san']}{b_verdict}")


def main():
    st.set_page_config(page_title="AI Chess Coach & Adaptive Puzzles", layout="wide")
    init_session_state()

    # --- Sidebar: Mode Selection & Profile ---
    st.sidebar.header("Training Mode")
    selected_mode = st.sidebar.radio(
        "Choose Activity:",
        options=["Play Game", "Chess Puzzles"],
        index=0 if st.session_state.app_mode == "Play Game" else 1,
        horizontal=True,
    )
    if selected_mode != st.session_state.app_mode:
        st.session_state.app_mode = selected_mode
        if selected_mode == "Chess Puzzles" and st.session_state.current_puzzle is None:
            load_next_puzzle(st.session_state.puzzle_section)
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.header("Player Profile")
    player_input = st.sidebar.text_input(
        "Enter Player Name:",
        value=st.session_state.player_name,
        placeholder="e.g. Kasparov",
    )
    if player_input:
        clean_name = player_input.strip()
        st.session_state.player_name = clean_name

        if st.session_state.loaded_puzzle_player.lower() != clean_name.lower():
            st.session_state.puzzle_stats = load_puzzle_progress(clean_name)
            st.session_state.loaded_puzzle_player = clean_name

        stats = get_player_stats(clean_name)
        st.session_state.player_accuracy_stats = stats
        total_p_att = sum(
            st.session_state.puzzle_stats[s]["attempted"]
            for s in ["Opening", "Middlegame", "Endgame"]
        )
        total_p_cor = sum(
            st.session_state.puzzle_stats[s]["correct"]
            for s in ["Opening", "Middlegame", "Endgame"]
        )
        p_acc = (total_p_cor / total_p_att * 100) if total_p_att else 0.0

        if stats["is_new"] and total_p_att == 0:
            st.sidebar.info(f"Welcome, **{clean_name}**! New profile ready.")
        else:
            win_rate = (stats["wins"] / stats["total_games"] * 100) if stats["total_games"] else 0
            accuracy_summary = (
                f"{stats['average_accuracy']:.1f}% across {stats['accuracy_game_count']} games"
                if stats["accuracy_game_count"]
                else "No saved game accuracy yet"
            )
            st.sidebar.success(
                f"**{clean_name}**'s Record:\n\n"
                f"- Match Wins: **{stats['wins']}** / {stats['total_games']} ({win_rate:.1f}%)\n"
                f"- Overall Move Accuracy: **{accuracy_summary}**\n"
                f"- Magic Accuracy Badges: **{stats['accuracy_badge_games']}**\n"
                f"- Puzzles Solved: **{total_p_cor}** / {total_p_att} ({p_acc:.0f}%)"
            )
    else:
        st.session_state.player_accuracy_stats = {}
        st.sidebar.warning(
            "Enter your name to save & restore your match and puzzle records in DynamoDB."
        )

    st.sidebar.markdown("---")

    if st.session_state.app_mode == "Chess Puzzles":
        st.sidebar.header("Puzzle Section & Progress")
        section = st.sidebar.radio(
            "Select Phase:",
            options=["Opening", "Middlegame", "Endgame"],
            index=["Opening", "Middlegame", "Endgame"].index(st.session_state.puzzle_section),
        )
        if section != st.session_state.puzzle_section:
            st.session_state.puzzle_section = section
            load_next_puzzle(section)
            st.rerun()

        render_puzzles_mode(section)
    else:
        render_play_game_mode()


if __name__ == "__main__":
    main()
