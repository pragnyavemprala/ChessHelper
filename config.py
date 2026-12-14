from typing import List
import chess
from pydantic import BaseModel, Field
import streamlit as st


# ==========================================
# 1. Secrets & Configuration
# ==========================================
def load_config() -> dict:
    """Loads required secrets and configuration keys."""
    try:
        return {
            "openai_api_key": st.secrets["OPENAI_API_KEY"],
            "coach_prompt": st.secrets["COACH_PROMPT"],
            "model_id": st.secrets.get("MODEL_NAME") or "gpt-6-luna",
            "astra_model_id": st.secrets.get("ASTRA_MODEL_NAME") or "gpt-6.2-astra",
            "aws_access_key": st.secrets.get("AWS_ACCESS_KEY_ID"),
            "aws_secret_key": st.secrets.get("AWS_SECRET_ACCESS_KEY"),
            "aws_region": st.secrets.get("AWS_DEFAULT_REGION", "us-east-1"),
            "table_name": st.secrets.get("DYNAMODB_TABLE", "chess_games"),
        }
    except Exception as exc:
        st.error(f"Missing configuration secrets: {exc}")
        st.stop()


CONFIG = load_config()
PUZZLE_RECORD_ID = "PUZZLE_PROGRESS_PROFILE"


# ==========================================
# 2. Pydantic Schema for AI Puzzle Generation
# ==========================================
class GeneratedPuzzle(BaseModel):
    title: str = Field(description="Short descriptive name of the tactical or positional puzzle.")
    fen: str = Field(description="Valid, legal chess FEN string for the puzzle starting position.")
    solution: List[str] = Field(
        description=(
            "Exact sequence of 1 to 5 moves in Standard Algebraic Notation (SAN) starting with the side to move in the FEN. "
            "If multi-move (3 or 5 plies), include the opponent's forced replies at odd indices."
        )
    )
    theme: str = Field(description="Core chess tactical or strategic motif (e.g., Pin, Fork, Lucena Bridge, Greek Gift).")
    hint: str = Field(description="One helpful Socratic hint without naming the exact move or destination square.")


# ==========================================
# 3. Opening Repertoire, Time Controls & Fallback Puzzles
# ==========================================
OPENINGS = {
    "Free Play (Standard Start)": {
        "color": None,
        "moves": [],
        "description": "Standard starting position. Choose either White or Black.",
    },
    "Italian Game (White)": {
        "color": chess.WHITE,
        "moves": ["e4", "e5", "Nf3", "Nc6", "Bc4"],
        "description": "Classical open game targeting f7 and rapid kingside development.",
    },
    "Ruy Lopez (White)": {
        "color": chess.WHITE,
        "moves": ["e4", "e5", "Nf3", "Nc6", "Bb5"],
        "description": "Applies immediate pressure to Black's knight defending the e5 pawn.",
    },
    "Queen's Gambit (White)": {
        "color": chess.WHITE,
        "moves": ["d4", "d5", "c4"],
        "description": "Offers a flank pawn to gain central control.",
    },
    "London System (White)": {
        "color": chess.WHITE,
        "moves": ["d4", "d5", "Bf4"],
        "description": "Solid, principled setup with early dark-squared bishop development.",
    },
    "Sicilian Defense (Black)": {
        "color": chess.BLACK,
        "moves": ["e4", "c5"],
        "description": "Asymmetrical counter-attack fighting for d4 from the flank.",
    },
    "French Defense (Black)": {
        "color": chess.BLACK,
        "moves": ["e4", "e6", "d4", "d5"],
        "description": "Solid pawn chain challenging White's center immediately.",
    },
    "Caro-Kann Defense (Black)": {
        "color": chess.BLACK,
        "moves": ["e4", "c6", "d4", "d5"],
        "description": "Supports ...d5 without blocking the light-squared bishop.",
    },
    "King's Indian Defense (Black)": {
        "color": chess.BLACK,
        "moves": ["d4", "Nf6", "c4", "g6"],
        "description": "Hypermodern defense allowing White a broad center before striking back.",
    },
}

OPENING_BOOK_TOP5 = {
    chess.STARTING_FEN: [
        {"rank": 1, "san": "e4", "uci": "e2e4", "eval": "+0.30"},
        {"rank": 2, "san": "d4", "uci": "d2d4", "eval": "+0.28"},
        {"rank": 3, "san": "Nf3", "uci": "g1f3", "eval": "+0.25"},
        {"rank": 4, "san": "c4", "uci": "c2c4", "eval": "+0.22"},
        {"rank": 5, "san": "g3", "uci": "g2g3", "eval": "+0.15"},
    ],
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1": [
        {"rank": 1, "san": "c5", "uci": "c7c5", "eval": "+0.25"},
        {"rank": 2, "san": "e5", "uci": "e7e5", "eval": "+0.28"},
        {"rank": 3, "san": "e6", "uci": "e7e6", "eval": "+0.32"},
        {"rank": 4, "san": "c6", "uci": "c7c6", "eval": "+0.34"},
        {"rank": 5, "san": "d6", "uci": "d7d6", "eval": "+0.45"},
    ],
    "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1": [
        {"rank": 1, "san": "Nf6", "uci": "g8f6", "eval": "+0.25"},
        {"rank": 2, "san": "d5", "uci": "d7d5", "eval": "+0.28"},
        {"rank": 3, "san": "e6", "uci": "e7e6", "eval": "+0.32"},
        {"rank": 4, "san": "f5", "uci": "f7f5", "eval": "+0.45"},
        {"rank": 5, "san": "c6", "uci": "c7c6", "eval": "+0.48"},
    ],
}

TIME_CONTROLS = {
    "Bullet (1+0)": (60, 0),
    "Blitz (3+2)": (180, 2),
    "Blitz (5+3)": (300, 3),
    "Rapid (10+0)": (600, 0),
    "Rapid (15+10)": (900, 10),
    "Classical (25+5)": (1500, 5),
    "Unlimited": (None, 0),
}

FALLBACK_PUZZLES = {
    "Opening": [
        {
            "id": "fb_op_1",
            "difficulty": 1,
            "title": "Scholar's Mate Execution",
            "fen": "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
            "solution": ["Qxf7#"],
            "theme": "Weak f7 Square",
            "hint": "Look at Black's weakest square near the king, attacked by both queen and bishop.",
        },
        {
            "id": "fb_op_2",
            "difficulty": 2,
            "title": "Fried Liver Attack Fork",
            "fen": "r1bqkb1r/ppp2ppp/2n5/3np1N1/2B5/8/PPPP1PPP/RNBQK2R w KQkq - 0 6",
            "solution": ["Nxf7"],
            "theme": "Royal Fork on f7",
            "hint": "Sacrifice the knight on f7 to fork Black's queen and rook.",
        },
    ],
    "Middlegame": [
        {
            "id": "fb_mg_1",
            "difficulty": 1,
            "title": "Back-Rank Checkmate",
            "fen": "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
            "solution": ["Rd8#"],
            "theme": "Back-Rank Weakness",
            "hint": "Black's king has no luft behind its own pawns.",
        },
        {
            "id": "fb_mg_2",
            "difficulty": 2,
            "title": "Discovered Attack on the Queen",
            "fen": "3q2k1/5ppp/8/3B4/8/3R4/5PPP/6K1 w - - 0 1",
            "solution": ["Bxf7+", "Kxf7", "Rxd8"],
            "theme": "Discovered Attack",
            "hint": "Move your bishop with check so your rook uncovers an attack on Black's queen.",
        },
    ],
    "Endgame": [
        {
            "id": "fb_eg_1",
            "difficulty": 1,
            "title": "Ladder Checkmate",
            "fen": "7k/R7/1R6/8/8/8/8/6K1 w - - 0 1",
            "solution": ["Rb8#"],
            "theme": "Two-Rook Mate",
            "hint": "Your rook on a7 cuts off the 7th rank. Deliver mate on the 8th rank.",
        },
        {
            "id": "fb_eg_2",
            "difficulty": 2,
            "title": "Rook Skewer on the 8th Rank",
            "fen": "3k3r/8/8/8/8/8/8/R3K3 w - - 0 1",
            "solution": ["Ra8+", "Kc7", "Rxh8"],
            "theme": "Linear Skewer",
            "hint": "Check the king along the 8th rank to win the rook behind it.",
        },
    ],
}

def default_puzzle_stats() -> dict:
    """Returns clean default puzzle tracking structure for all three phases."""
    return {
        "Opening": {
            "level": 1,
            "attempted": 0,
            "correct": 0,
            "streak": 0,
            "seen_titles": [],
            "seen_fens": [],
            "missed_themes": [],
        },
        "Middlegame": {
            "level": 1,
            "attempted": 0,
            "correct": 0,
            "streak": 0,
            "seen_titles": [],
            "seen_fens": [],
            "missed_themes": [],
        },
        "Endgame": {
            "level": 1,
            "attempted": 0,
            "correct": 0,
            "streak": 0,
            "seen_titles": [],
            "seen_fens": [],
            "missed_themes": [],
        },
    }
```[cite: 1]
