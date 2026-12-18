from datetime import datetime, timezone
from decimal import Decimal
import uuid

import boto3
from boto3.dynamodb.conditions import Key
import streamlit as st

from config import CONFIG, PUZZLE_RECORD_ID, default_puzzle_stats


@st.cache_resource
def get_dynamo_table():
    """Initializes and caches the DynamoDB table resource."""
    try:
        session = boto3.Session(
            aws_access_key_id=CONFIG["aws_access_key"],
            aws_secret_access_key=CONFIG["aws_secret_key"],
            region_name=CONFIG["aws_region"],
        )
        dynamodb = session.resource("dynamodb")
        return dynamodb.Table(CONFIG["table_name"])
    except Exception as exc:
        st.error(f"Failed to connect to DynamoDB: {exc}")
        return None


def get_player_stats(player_name: str) -> dict:
    """Loads match history and cumulative accuracy achievements for a player."""
    empty_stats = {
        "total_games": 0,
        "wins": 0,
        "is_new": True,
        "average_accuracy": 0.0,
        "accuracy_game_count": 0,
        "accuracy_badge_games": 0,
    }
    table = get_dynamo_table()
    if not table or not player_name:
        return empty_stats

    try:
        items = []
        query_args = {
            "KeyConditionExpression": Key("player_name").eq(player_name.strip().lower())
        }
        while True:
            response = table.query(**query_args)
            items.extend(
                item
                for item in response.get("Items", [])
                if item.get("game_id") != PUZZLE_RECORD_ID
            )
            last_key = response.get("LastEvaluatedKey")
            if not last_key:
                break
            query_args["ExclusiveStartKey"] = last_key

        wins = sum(1 for item in items if item.get("game_status") == "Player Won")
        accuracy_records = [
            item
            for item in items
            if item.get("game_status") == "Player Won" and "player_accuracy" in item
        ]
        average_accuracy = (
            sum(float(item["player_accuracy"]) for item in accuracy_records)
            / len(accuracy_records)
            if accuracy_records
            else 0.0
        )
        accuracy_badge_games = sum(
            1 for item in accuracy_records if float(item.get("player_accuracy", 0)) > 50
        )

        return {
            "total_games": len(items),
            "wins": wins,
            "is_new": not items,
            "average_accuracy": average_accuracy,
            "accuracy_game_count": len(accuracy_records),
            "accuracy_badge_games": accuracy_badge_games,
        }
    except Exception as exc:
        st.warning(f"Could not retrieve player statistics: {exc}")
        return empty_stats


def load_puzzle_progress(player_name: str) -> dict:
    """Loads saved puzzle stats, levels, and missed themes from DynamoDB for `player_name`."""
    base = default_puzzle_stats()
    table = get_dynamo_table()
    if not table or not player_name:
        return base

    try:
        resp = table.get_item(
            Key={
                "player_name": player_name.strip().lower(),
                "game_id": PUZZLE_RECORD_ID,
            }
        )
        item = resp.get("Item")
        if not item or "sections" not in item:
            return base

        saved_sections = item["sections"]
        for sec in ["Opening", "Middlegame", "Endgame"]:
            if sec in saved_sections:
                sec_data = saved_sections[sec]
                base[sec]["level"] = int(sec_data.get("level", 1))
                base[sec]["attempted"] = int(sec_data.get("attempted", 0))
                base[sec]["correct"] = int(sec_data.get("correct", 0))
                base[sec]["streak"] = int(sec_data.get("streak", 0))
                base[sec]["seen_titles"] = list(sec_data.get("seen_titles", []))[-30:]
                base[sec]["seen_fens"] = list(sec_data.get("seen_fens", []))[-30:]
                base[sec]["missed_themes"] = list(sec_data.get("missed_themes", []))[-15:]
        return base
    except Exception:
        return base


def save_puzzle_progress(player_name: str, puzzle_stats: dict) -> bool:
    """Persists puzzle record, accuracy, difficulty levels, and missed themes to DynamoDB."""
    table = get_dynamo_table()
    if not table or not player_name:
        return False

    clean_sections = {}
    total_attempted = 0
    total_correct = 0

    for sec in ["Opening", "Middlegame", "Endgame"]:
        data = puzzle_stats.get(sec, {})
        att = int(data.get("attempted", 0))
        cor = int(data.get("correct", 0))
        total_attempted += att
        total_correct += cor

        clean_sections[sec] = {
            "level": int(data.get("level", 1)),
            "attempted": att,
            "correct": cor,
            "streak": int(data.get("streak", 0)),
            "seen_titles": list(data.get("seen_titles", []))[-30:],
            "seen_fens": list(data.get("seen_fens", []))[-30:],
            "missed_themes": list(data.get("missed_themes", []))[-15:],
        }

    record = {
        "player_name": player_name.strip().lower(),
        "game_id": PUZZLE_RECORD_ID,
        "display_name": player_name.strip(),
        "record_type": "puzzle_progress",
        "total_attempted": total_attempted,
        "total_correct": total_correct,
        "sections": clean_sections,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    try:
        table.put_item(Item=record)
        return True
    except Exception as exc:
        st.warning(f"Could not save puzzle progress to DynamoDB: {exc}")
        return False


def save_game_record(
    player_name: str,
    status: str,
    history: list,
    summary: str,
    chat_messages: list,
    player_accuracy: float | None = None,
    accuracy_best_moves: int | None = None,
    accuracy_move_count: int | None = None,
) -> bool:
    """Saves the game, summary, move accuracy, and chat transcript to DynamoDB."""
    table = get_dynamo_table()
    if not table or not player_name:
        return False

    player_moves = [m["san"] for i, m in enumerate(history) if i % 2 == 0]
    ai_moves = [m["san"] for i, m in enumerate(history) if i % 2 != 0]
    formatted_chat = [
        f"{msg['role'].upper()}: {msg['content']}"
        for msg in chat_messages
        if msg.get("role") != "system"
    ]

    record = {
        "player_name": player_name.strip().lower(),
        "game_id": f"{datetime.now(timezone.utc).isoformat()}_{uuid.uuid4().hex[:6]}",
        "display_name": player_name.strip(),
        "game_status": status,
        "player_moves": player_moves,
        "ai_moves": ai_moves,
        "summary": summary,
        "chat_transcript": formatted_chat,
        "total_moves": len(history),
    }
    if status == "Player Won" and player_accuracy is not None:
        record.update(
            {
                "player_accuracy": Decimal(str(round(player_accuracy, 2))),
                "accuracy_best_moves": int(accuracy_best_moves or 0),
                "accuracy_move_count": int(accuracy_move_count or 0),
            }
        )

    try:
        table.put_item(Item=record)
        return True
    except Exception as exc:
        st.error(f"Error saving match to DynamoDB: {exc}")
        return False
