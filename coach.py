from concurrent.futures import ThreadPoolExecutor
import random
import uuid

import chess
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
import streamlit as st

from config import CONFIG, FALLBACK_PUZZLES, GeneratedPuzzle
from db import save_puzzle_progress
from engine import STOCKFISH, execute_ai_move, get_ranked_move_options

ANALYSIS_EXECUTOR = ThreadPoolExecutor(max_workers=2)


@st.cache_resource
def load_chat_models():
    """Initializes standard and Astra LLM clients."""
    chat_model = init_chat_model(
        model=CONFIG["model_id"],
        model_provider="openai",
        api_key=CONFIG["openai_api_key"],
    )
    astra_model = init_chat_model(
        model=CONFIG["astra_model_id"],
        model_provider="openai",
        api_key=CONFIG["openai_api_key"],
    )
    return chat_model, astra_model


CHAT_MODEL, ASTRA_MODEL = load_chat_models()


def analyze_move_task(move_history_snapshot):
    """Runs in background thread for Coach's Corner badge and summary."""
    try:
        if not move_history_snapshot:
            return None, ""
        moves_str = ", ".join([m["san"] for m in move_history_snapshot])
        system_text = CONFIG["coach_prompt"].replace("{moves_str}", moves_str)

        messages = [
            SystemMessage(content=system_text),
            HumanMessage(content=f"Current move history: {moves_str}. Analyze the last move played."),
        ]
        response = CHAT_MODEL.invoke(messages)
        analysis = response.content

        verdict = ""
        for category in ["[GOOD]", "[INACCURACY]", "[MISTAKE]", "[BLUNDER]"]:
            if category in analysis.upper():
                verdict = category
                break

        return analysis, verdict
    except Exception as exc:
        return f"Coach analysis unavailable: {exc}", ""


def generate_turn_coaching_bundle(
    fen_before_move: str,
    board_after: chess.Board,
    move_history: list,
    ranked_options: list,
    chosen_san: str,
    ai_san: str | None,
    player_color: chess.Color,
    opening_name: str,
) -> tuple[str, str]:
    """
    Single LLM call returning BOTH:
    1. Ranked feedback on candidate options (starting with #1 Best Move).
    2. Socratic guided chat feedback evaluating the played move vs. AI reply.
    """
    user_color_str = "White" if player_color == chess.WHITE else "Black"
    moves_str = ", ".join([m["san"] for m in move_history])
    options_summary = "\n".join(
        [
            f"Rank #{opt['rank']}: {opt['san']} (Eval: {opt['eval']})"
            + (" <-- STUDENT PLAYED" if opt["san"] == chosen_san else "")
            for opt in ranked_options
        ]
    )

    system_instructions = (
        "You are a concise, Socratic Chess Grandmaster Coach.\n"
        f"Opening: {opening_name} | Student Color: {user_color_str}\n"
        f"FEN before student move: {fen_before_move}\n"
        f"Student Played: {chosen_san} | AI Replied: {ai_san or 'Game Over'}\n"
        f"Full Move History: {moves_str}\n\n"
        f"Candidate Options Ranked Best to Next Best:\n{options_summary}\n\n"
        "Output TWO clearly separated sections using the exact delimiter `===CHAT_COACH===`:\n\n"
        "SECTION 1 (Before delimiter): Ranked breakdown of EVERY option starting with **#1 (Best Move)** down to the last option. "
        "Give 1 crisp bullet per option explaining why it is best, playable, or flawed, and tag the student's move with `(Your Move)`.\n\n"
        "===CHAT_COACH===\n\n"
        "SECTION 2 (After delimiter): Socratic chat reply to the student:\n"
        f"- Evaluate **{chosen_san}** relative to the opening and the AI's reply (**{ai_san or 'Game Over'}**).\n"
        "- If GOOD: give an encouraging message.\n"
        "- If FLAWED: explain the flaw and give 1-2 hints.\n"
        "- CRITICAL: NEVER reveal or name the exact move or destination square to play next.\n"
        "- End by asking the student for their next move."
    )

    try:
        response = ASTRA_MODEL.invoke(
            [
                SystemMessage(content=system_instructions),
                HumanMessage(content=f"I played {chosen_san}. Review the options and guide my next turn."),
            ]
        )
        raw = response.content
        if "===CHAT_COACH===" in raw:
            options_part, chat_part = raw.split("===CHAT_COACH===", 1)
            return options_part.strip(), chat_part.strip()
        return raw.strip(), raw.strip()
    except Exception:
        lines = []
        for opt in ranked_options:
            tag = " **(Your Move)**" if opt["san"] == chosen_san else ""
            best_label = " — Best Move" if opt["rank"] == 1 else ""
            lines.append(f"- **#{opt['rank']}. {opt['san']}** (`{opt['eval']}`){best_label}{tag}")
        if ranked_options and chosen_san not in {o["san"] for o in ranked_options}:
            lines.append(f"- **Your Move ({chosen_san}):** Played outside the top {len(ranked_options)} options.")

        next_prompt = "What is your next move?" if not board_after.is_game_over() else "Game over!"
        chat_fallback = (
            f"You played **{chosen_san}**"
            + (f" and the AI answered with **{ai_san}**." if ai_san else ".")
            + f" Look at how the center and piece activity changed. {next_prompt}"
        )
        return "\n".join(lines), chat_fallback


def evaluate_candidate_move_with_astra(board, move_history, proposed_move_text, player_color):
    """Uses GPT-6.2 Astra to evaluate a candidate move before the player commits."""
    moves_str = ", ".join([m["san"] for m in move_history]) if move_history else "No moves made yet"
    user_color_str = "White" if player_color == chess.WHITE else "Black"
    legal_sans = ", ".join([board.san(m) for m in board.legal_moves])

    system_instructions = (
        "You are GPT-6.2 Astra, a strict, Socratic Chess Grandmaster coach helping a student learn before they commit to a move.\n"
        f"The student is playing as {user_color_str}.\n"
        f"Current FEN: {board.fen()}\n"
        f"Move History: {moves_str}\n"
        f"Legal Moves in this position: {legal_sans}\n\n"
        "STRICT RULES:\n"
        "1. Evaluate ONLY the candidate move they proposed.\n"
        "2. If GOOD: encourage them to play it.\n"
        "3. If FLAWED: explain the flaw and give a directional hint without revealing the actual best move.\n"
        "4. NEVER recommend, suggest, name, or hint at any specific alternative move.\n"
        "5. End by asking what move they would like to play."
    )

    formatted_messages = [
        SystemMessage(content=system_instructions),
        HumanMessage(content=f"I am thinking of playing: {proposed_move_text}"),
    ]

    try:
        response = ASTRA_MODEL.invoke(formatted_messages)
        return response.content
    except Exception as exc:
        return f"Astra could not evaluate that move right now: {exc}. What move would you like to play?"


def generate_game_summary(move_history, result_text, chat_messages):
    """Generates an end-of-game summary review incorporating move history and chat exchanges."""
    moves_str = ", ".join([m["san"] for m in move_history])
    chat_snippet = "\n".join([f"{msg['role']}: {msg['content']}" for msg in chat_messages[-6:]])
    messages = [
        SystemMessage(content=CONFIG["coach_prompt"]),
        HumanMessage(
            content=f"Game finished with result '{result_text}'. Moves: {moves_str}. Recent Coach/Player Chat: {chat_snippet}. Provide a concise 2-3 sentence match summary."
        ),
    ]
    try:
        response = CHAT_MODEL.invoke(messages)
        return response.content
    except Exception:
        return "Game concluded."


def validate_and_verify_puzzle(candidate: GeneratedPuzzle, section: str, difficulty: int) -> dict | None:
    """
    Validates that the LLM-generated FEN is legal, the board is not already over,
    all solution moves are strictly legal SANs, and aligns the first move with Stockfish.
    """
    try:
        board = chess.Board(candidate.fen)
        if not board.is_valid() or board.is_game_over() or not candidate.solution:
            return None

        verified_solution = []
        sim_board = board.copy()

        for idx, san_str in enumerate(candidate.solution):
            cleaned_san = san_str.strip()
            move = sim_board.parse_san(cleaned_san)
            if move not in sim_board.legal_moves:
                return None

            if idx == 0 and STOCKFISH:
                try:
                    STOCKFISH.set_skill_level(20)
                    STOCKFISH.set_depth(10)
                    STOCKFISH.set_fen_position(sim_board.fen())
                    sf_best_uci = STOCKFISH.get_best_move_time(80)
                    if sf_best_uci:
                        sf_move = chess.Move.from_uci(sf_best_uci)
                        if sf_move in sim_board.legal_moves and sf_move != move:
                            test_b = sim_board.copy()
                            test_b.push(move)
                            if not test_b.is_checkmate():
                                verified_solution = [sim_board.san(sf_move)]
                                break
                except Exception:
                    pass

            verified_solution.append(sim_board.san(move))
            sim_board.push(move)
            if sim_board.is_game_over():
                break

        if not verified_solution:
            return None

        return {
            "id": f"ai_{section.lower()}_{uuid.uuid4().hex[:8]}",
            "difficulty": difficulty,
            "title": candidate.title,
            "fen": board.fen(),
            "solution": verified_solution,
            "theme": candidate.theme,
            "hint": candidate.hint,
            "source": "OpenAI Generated",
        }
    except Exception:
        return None


def generate_ai_puzzle(
    section: str,
    difficulty: int,
    seen_titles: list,
    seen_fens: list,
    target_weak_theme: str | None = None,
) -> dict:
    """Calls OpenAI structured output to generate a non-repeating puzzle for `section`."""
    difficulty_guide = {
        1: "Level 1 (Beginner): 1-move mate, hanging piece capture, or simple 1-move fork.",
        2: "Level 2 (Developing): 1-to-3 ply tactical motif (pin, skewer, discovered attack, or opening trap).",
        3: "Level 3 (Intermediate): 3-ply forcing combination, sacrifice on f7/h7, or key endgame opposition.",
        4: "Level 4 (Advanced): Multi-move tactical sequence, Lucena/Philidor rook technique, or deep counter-attack.",
        5: "Level 5+ (Master): Complex quiet move, Zugzwang, or multi-step sacrificial combination.",
    }
    diff_desc = difficulty_guide.get(min(difficulty, 5), difficulty_guide[5])

    avoid_titles = ", ".join(seen_titles[-15:]) if seen_titles else "None yet"
    avoid_fens = "\n".join(seen_fens[-10:]) if seen_fens else "None yet"

    reinforcement_directive = (
        f"PRIORITY REINFORCEMENT FOCUS: The student recently struggled with the tactical/positional motif **'{target_weak_theme}'**. "
        f"Compose a BRAND-NEW board position (different FEN and piece placement) that tests this exact '{target_weak_theme}' concept so they can practice and master it!"
        if target_weak_theme
        else "Choose a fresh tactical or positional motif appropriate for this game phase."
    )

    system_prompt = (
        "You are a Chess Grandmaster Puzzle Composer generating unique, verified tactical and positional puzzles.\n"
        f"Phase Section: {section}\n"
        f"Target Difficulty: {diff_desc}\n"
        f"{reinforcement_directive}\n\n"
        "STRICT COMPOSITION RULES:\n"
        "1. Compose a completely NEW, realistic chess position appropriate for the requested phase.\n"
        "2. Ensure the FEN is 100% legal (exactly one White king, one Black king, no pawns on 1st/8th ranks, side not to move is NOT in check).\n"
        "3. Provide exact legal SAN moves in `solution` (1 move for 1-ply puzzles, or 3 moves [player, opponent forced reply, player finisher] for combinations).\n"
        f"4. NEVER repeat any of these previously generated puzzle titles: [{avoid_titles}]\n"
        f"5. NEVER reuse any of these previous FENs:\n{avoid_fens}"
    )

    structured_llm = ASTRA_MODEL.with_structured_output(GeneratedPuzzle)

    for _ in range(2):
        try:
            candidate = structured_llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(
                        content=f"Generate a fresh, non-repeating {section} chess puzzle at Difficulty Level {difficulty}."
                    ),
                ]
            )
            if candidate and candidate.fen not in seen_fens:
                verified = validate_and_verify_puzzle(candidate, section, difficulty)
                if verified:
                    verified["is_reinforcement"] = bool(target_weak_theme)
                    return verified
        except Exception:
            continue

    backup_pool = FALLBACK_PUZZLES[section]
    unseen_backups = [p for p in backup_pool if p["fen"] not in seen_fens]
    chosen = dict(random.choice(unseen_backups or backup_pool))
    chosen["difficulty"] = difficulty
    chosen["source"] = "Curated Backup"
    chosen["is_reinforcement"] = bool(target_weak_theme)
    return chosen


def load_next_puzzle(section: str):
    """Generates and loads a new OpenAI puzzle, prioritizing weak themes from missed attempts."""
    stats = st.session_state.puzzle_stats[section]
    target_diff = stats["level"]
    missed_queue = stats.get("missed_themes", [])
    target_weak_theme = missed_queue[0] if missed_queue else None

    spinner_msg = (
        f"🔁 Generating reinforcement {section} puzzle on **{target_weak_theme}**..."
        if target_weak_theme
        else f"✨ Generating unique Level {target_diff} {section} puzzle via OpenAI..."
    )

    with st.spinner(spinner_msg):
        puzzle = generate_ai_puzzle(
            section=section,
            difficulty=target_diff,
            seen_titles=stats["seen_titles"],
            seen_fens=stats["seen_fens"],
            target_weak_theme=target_weak_theme,
        )

    stats["seen_titles"].append(puzzle["title"])
    stats["seen_fens"].append(puzzle["fen"])

    st.session_state.current_puzzle = puzzle
    st.session_state.puzzle_board = chess.Board(puzzle["fen"])
    st.session_state.puzzle_step = 0
    st.session_state.puzzle_solved = False
    st.session_state.puzzle_counted_attempt = False
    st.session_state.puzzle_failed_attempts = 0
    st.session_state.puzzle_options_fen = None
    st.session_state.puzzle_shuffled_options = []

    if st.session_state.player_name:
        save_puzzle_progress(st.session_state.player_name, st.session_state.puzzle_stats)

    turn_label = "White" if st.session_state.puzzle_board.turn == chess.WHITE else "Black"
    reinforce_tag = (
        f"\n\n🎯 *Reinforcement Drill: Practicing **{target_weak_theme}** from a previous miss.*"
        if target_weak_theme
        else ""
    )

    st.session_state.puzzle_feedback = (
        f"🧩 **Level {puzzle['difficulty']} — {puzzle['title']}** *(Theme: {puzzle['theme']})*\n\n"
        f"You are playing **{turn_label}**. Find the strongest move!{reinforce_tag}"
    )
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": (
                f"🧩 **New {section} Puzzle (Level {puzzle['difficulty']}): {puzzle['title']}**\n\n"
                f"Theme: *{puzzle['theme']}* — Find the best move for **{turn_label}**!{reinforce_tag}"
            ),
        }
    )


def evaluate_puzzle_attempt(move: chess.Move):
    """Validates a player's move against the puzzle solution and updates progress."""
    puzzle = st.session_state.current_puzzle
    board = st.session_state.puzzle_board
    step = st.session_state.puzzle_step
    section = st.session_state.puzzle_section
    stats = st.session_state.puzzle_stats[section]

    expected_san = puzzle["solution"][step]
    played_san = board.san(move)

    board_copy = board.copy()
    board_copy.push(move)
    is_correct = (played_san == expected_san) or board_copy.is_checkmate()

    if is_correct:
        board.push(move)
        st.session_state.puzzle_step += 1
        st.session_state.puzzle_options_fen = None
        st.session_state.puzzle_shuffled_options = []

        if st.session_state.puzzle_step < len(puzzle["solution"]):
            opp_san = puzzle["solution"][st.session_state.puzzle_step]
            opp_move = board.parse_san(opp_san)
            board.push(opp_move)
            st.session_state.puzzle_step += 1

            msg = (
                f"✅ **{played_san}** is spot-on! The opponent replied **{opp_san}**. "
                "Keep calculating—what is your winning follow-up move?"
            )
            st.session_state.puzzle_feedback = msg
            st.session_state.messages.append({"role": "user", "content": f"Puzzle move: **{played_san}**"})
            st.session_state.messages.append({"role": "assistant", "content": msg})
        else:
            st.session_state.puzzle_solved = True

            if not st.session_state.puzzle_counted_attempt:
                stats["attempted"] += 1
                if st.session_state.puzzle_failed_attempts == 0:
                    stats["correct"] += 1
                    stats["streak"] += 1
                st.session_state.puzzle_counted_attempt = True

            cleared_theme_note = ""
            if puzzle.get("theme") in stats["missed_themes"] and st.session_state.puzzle_failed_attempts == 0:
                stats["missed_themes"].remove(puzzle["theme"])
                cleared_theme_note = f"\n\n✨ **Pattern Mastered!** Cleared **{puzzle['theme']}** from your practice queue."

            leveled_up = False
            if stats["streak"] >= 2:
                stats["level"] += 1
                stats["streak"] = 0
                leveled_up = True

            if st.session_state.player_name:
                save_puzzle_progress(st.session_state.player_name, st.session_state.puzzle_stats)

            acc_pct = (stats["correct"] / stats["attempted"] * 100) if stats["attempted"] else 0.0
            score_line = f"📊 **{section} Record:** **{stats['correct']} / {stats['attempted']}** correct ({acc_pct:.0f}%)"

            level_note = (
                f"\n\n🚀 **Level Up!** You've advanced to **Level {stats['level']}** in {section} puzzles!"
                if leveled_up
                else f"\n\n🔥 Streak: **{stats['streak']}/2** (Solve {2 - stats['streak']} more cleanly to reach Level {stats['level'] + 1}!)"
            )

            msg = (
                f"🎉 **Puzzle Solved!** **{played_san}** nails the **{puzzle['theme']}** pattern.\n\n"
                f"{score_line}{cleared_theme_note}{level_note}\n\nClick **Next Puzzle ➡️** to continue!"
            )
            st.session_state.puzzle_feedback = msg
            st.session_state.messages.append({"role": "user", "content": f"Puzzle move: **{played_san}**"})
            st.session_state.messages.append({"role": "assistant", "content": msg})
    else:
        st.session_state.puzzle_failed_attempts += 1
        stats["streak"] = 0

        if not st.session_state.puzzle_counted_attempt:
            stats["attempted"] += 1
            st.session_state.puzzle_counted_attempt = True

        theme_name = puzzle.get("theme", "Tactical Motif")
        if theme_name not in stats["missed_themes"]:
            stats["missed_themes"].append(theme_name)

        leveled_down = False
        if st.session_state.puzzle_failed_attempts >= 2 and stats["level"] > 1:
            stats["level"] -= 1
            leveled_down = True

        if st.session_state.player_name:
            save_puzzle_progress(st.session_state.player_name, st.session_state.puzzle_stats)

        flaw_prompt = (
            "You are a Socratic Chess Puzzle Coach.\n"
            f"Puzzle Title: {puzzle['title']} | Theme: {puzzle['theme']}\n"
            f"Current FEN: {board.fen()}\n"
            f"Student tried: {played_san} (Incorrect)\n"
            f"Coach Hint: {puzzle['hint']}\n\n"
            "STRICT RULES:\n"
            f"1. Explain briefly in 1-2 sentences why **{played_san}** fails or misses the tactic.\n"
            "2. Give a helpful hint based on the theme without naming the solution move or destination square.\n"
            "3. Ask the student to try again."
        )
        try:
            resp = ASTRA_MODEL.invoke(
                [
                    SystemMessage(content=flaw_prompt),
                    HumanMessage(content=f"I tried {played_san} in this puzzle. Why didn't it work?"),
                ]
            )
            coach_hint_msg = resp.content
        except Exception:
            coach_hint_msg = (
                f"❌ **{played_san}** isn't the strongest move here. "
                f"**Hint:** {puzzle['hint']} Try again!"
            )

        coach_hint_msg += f"\n\n🔁 *Queued **{theme_name}** so we'll practice similar positions next.*"
        if leveled_down:
            coach_hint_msg += f"\n📉 *Difficulty adjusted to **Level {stats['level']}** to reinforce fundamentals.*"

        st.session_state.puzzle_feedback = coach_hint_msg
        st.session_state.messages.append({"role": "user", "content": f"Tried **{played_san}**"})
        st.session_state.messages.append({"role": "assistant", "content": coach_hint_msg})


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
    st.session_state.board.push(move)
    st.session_state.move_history.append({"san": san_move, "verdict": "Analyzing..."})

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
