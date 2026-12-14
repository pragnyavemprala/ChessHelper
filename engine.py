import base64
import random

import chess
import chess.svg
from stockfish import Stockfish
import streamlit as st

from config import CONFIG, OPENING_BOOK_TOP5


@st.cache_resource
def load_stockfish():
    """Initializes and caches the Stockfish engine."""
    possible_paths = ["/usr/games/stockfish", "/usr/bin/stockfish", "stockfish"]
    for path in possible_paths:
        try:
            return Stockfish(path=path, depth=10, parameters={"Threads": 1, "Hash": 32})
        except Exception:
            continue

    st.error("Engine Error: Stockfish not found.")
    return None


STOCKFISH = load_stockfish()

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

STARTING_COUNTS = {
    chess.PAWN: 8,
    chess.KNIGHT: 2,
    chess.BISHOP: 2,
    chess.ROOK: 2,
    chess.QUEEN: 1,
}

PIECE_ICONS = {
    chess.QUEEN: "♕",
    chess.ROOK: "♖",
    chess.BISHOP: "♗",
    chess.KNIGHT: "♘",
    chess.PAWN: "♙",
}


def get_material_and_captures(board: chess.Board, player_color: chess.Color) -> dict:
    """
    Returns captured pieces and material advantage from `player_color`'s perspective.
    - `taken_by_player`: pieces the player has captured from the opponent
    - `taken_by_ai`: pieces the AI has captured from the player
    - `advantage`: positive if player is ahead in material points, negative if behind
    """
    ai_color = not player_color

    def captured_by(capturer_color: chess.Color):
        victim_color = not capturer_color
        grouped = []
        for ptype in [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN]:
            remaining = len(board.pieces(ptype, victim_color))
            lost = max(0, STARTING_COUNTS[ptype] - remaining)
            if lost <= 0:
                continue
            icon = PIECE_ICONS[ptype]
            if ptype == chess.PAWN:
                grouped.append(f"{icon} ×{lost}" if lost > 1 else icon)
            else:
                grouped.extend([icon] * lost)
        return grouped

    player_points = sum(
        len(board.pieces(ptype, player_color)) * val for ptype, val in PIECE_VALUES.items()
    )
    ai_points = sum(
        len(board.pieces(ptype, ai_color)) * val for ptype, val in PIECE_VALUES.items()
    )

    return {
        "taken_by_player": captured_by(player_color),
        "taken_by_ai": captured_by(ai_color),
        "advantage": player_points - ai_points,
    }
    
def render_board(board, flipped=False) -> str:
    """Renders the chess board SVG as HTML, flipped if playing as Black."""
    if board is None or not isinstance(board, chess.Board):
        board = chess.Board()

    last_move = board.peek() if getattr(board, "move_stack", None) else None
    if not isinstance(last_move, chess.Move):
        last_move = None

    board_orientation = chess.BLACK if flipped else chess.WHITE

    try:
        if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
            board_svg = chess.svg.board(chess.Board(), orientation=board_orientation, size=450)
        else:
            board_svg = chess.svg.board(
                board,
                lastmove=last_move,
                orientation=board_orientation,
                size=450,
            )
    except Exception:
        try:
            board_svg = chess.svg.board(chess.Board(), orientation=board_orientation, size=450)
        except Exception as exc:
            return f"<p>Board preview unavailable: {exc}</p>"

    b64 = base64.b64encode(board_svg.encode("utf-8")).decode("utf-8")
    return f'<img src="data:image/svg+xml;base64,{b64}"/>'


def get_ranked_move_options(board: chess.Board, num_options: int = 5):
    """
    Returns up to `num_options` legal moves ranked from best to next-best,
    along with a randomized display list for multiple-choice buttons.
    """
    legal_moves = list(board.legal_moves)
    if not legal_moves:
        return [], []

    limit = min(num_options, len(legal_moves))
    current_fen = board.fen()

    if current_fen in OPENING_BOOK_TOP5:
        ranked = [dict(item) for item in OPENING_BOOK_TOP5[current_fen][:limit]]
        shuffled = list(ranked)
        random.shuffle(shuffled)
        return ranked, shuffled

    ranked = []
    if STOCKFISH:
        try:
            STOCKFISH.set_depth(8)
            STOCKFISH.set_fen_position(current_fen)
            top_moves = STOCKFISH.get_top_moves(limit)

            for idx, item in enumerate(top_moves, 1):
                uci_str = item.get("Move")
                move_obj = chess.Move.from_uci(uci_str)
                if move_obj in board.legal_moves:
                    san_str = board.san(move_obj)
                    cp = item.get("Centipawn")
                    mate = item.get("Mate")
                    if mate is not None:
                        eval_str = f"Mate in {abs(mate)}"
                    elif cp is not None:
                        eval_str = f"{cp / 100:+.2f}"
                    else:
                        eval_str = "N/A"
                    ranked.append(
                        {"rank": idx, "san": san_str, "uci": uci_str, "eval": eval_str}
                    )
        except Exception:
            ranked = []

    if len(ranked) < limit:
        existing_sans = {r["san"] for r in ranked}
        for m in legal_moves:
            if len(ranked) >= limit:
                break
            san_str = board.san(m)
            if san_str not in existing_sans:
                ranked.append(
                    {
                        "rank": len(ranked) + 1,
                        "san": san_str,
                        "uci": m.uci(),
                        "eval": "N/A",
                    }
                )
                existing_sans.add(san_str)

    shuffled = list(ranked)
    random.shuffle(shuffled)
    return ranked, shuffled


def execute_ai_move(board, skill_level):
    """Executes a Stockfish counter-move immediately."""
    if not STOCKFISH or board.is_game_over():
        return None
    try:
        STOCKFISH.set_skill_level(skill_level)
        STOCKFISH.set_fen_position(board.fen())
        best_move_uci = STOCKFISH.get_best_move_time(50)

        if best_move_uci:
            ai_move = chess.Move.from_uci(best_move_uci)
            ai_san = board.san(ai_move)
            board.push(ai_move)
            return ai_san
    except Exception:
        legal = list(board.legal_moves)
        if legal:
            ai_move = random.choice(legal)
            ai_san = board.san(ai_move)
            board.push(ai_move)
            return ai_san
    return None


def parse_player_move(board: chess.Board, text: str) -> chess.Move:
    """Parses user input into a valid chess.Move."""
    cleaned = text.strip()
    castling_map = {
        "0-0-0": "O-O-O",
        "o-o-o": "O-O-O",
        "ooo": "O-O-O",
        "0-0": "O-O",
        "o-o": "O-O",
        "oo": "O-O",
    }
    cleaned = castling_map.get(cleaned.lower(), cleaned)

    try:
        return board.parse_san(cleaned)
    except ValueError:
        pass

    try:
        uci_move = chess.Move.from_uci(cleaned.lower())
        if uci_move in board.legal_moves:
            return uci_move
    except ValueError:
        pass

    raise ValueError(f"'{text}' is not recognized as a legal SAN or UCI move.")
