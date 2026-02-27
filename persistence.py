"""JSON persistence for goals, progress, and chat history."""
from pathlib import Path
import json

DATA_DIR = Path(__file__).resolve().parent / "data"
GOALS_FILE = DATA_DIR / "goals.json"
PROGRESS_FILE = DATA_DIR / "progress.json"
CHAT_HISTORY_FILE = DATA_DIR / "chat_history.json"

DEFAULT_GOALS = {"goals": [], "risk_tolerance": "moderate"}
DEFAULT_PROGRESS = {"entries": []}
DEFAULT_CHAT = {"sessions": []}


def _ensure_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path, default: dict) -> dict:
    _ensure_dir()
    if not path.exists():
        return default.copy()
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return default.copy()


def save_json(path: Path, data: dict) -> None:
    _ensure_dir()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# --- Goals ---
def load_goals() -> dict:
    return load_json(GOALS_FILE, DEFAULT_GOALS)


def save_goals(data: dict) -> None:
    save_json(GOALS_FILE, data)


def get_risk_tolerance() -> str:
    return load_goals().get("risk_tolerance", "moderate")


def set_risk_tolerance(value: str) -> None:
    data = load_goals()
    data["risk_tolerance"] = value
    save_goals(data)


def get_goals_list() -> list:
    return load_goals().get("goals", [])


def add_goal(name: str, target_amount: float, current_amount: float = 0.0, deadline: str = "") -> None:
    data = load_goals()
    data.setdefault("goals", []).append({
        "name": name,
        "target_amount": float(target_amount),
        "current_amount": float(current_amount),
        "deadline": deadline or "",
    })
    save_goals(data)


def update_goal_progress(goal_index: int, current_amount: float) -> None:
    data = load_goals()
    goals = data.get("goals", [])
    if 0 <= goal_index < len(goals):
        goals[goal_index]["current_amount"] = float(current_amount)
        save_goals(data)


# --- Progress ---
def load_progress() -> dict:
    return load_json(PROGRESS_FILE, DEFAULT_PROGRESS)


def save_progress(data: dict) -> None:
    save_json(PROGRESS_FILE, data)


def add_progress_entry(goal_name: str, amount: float, note: str = "") -> None:
    data = load_progress()
    data.setdefault("entries", []).append({
        "goal_name": goal_name,
        "amount": float(amount),
        "note": note or "",
    })
    save_progress(data)


# --- Chat history ---
def load_chat_history() -> dict:
    return load_json(CHAT_HISTORY_FILE, DEFAULT_CHAT)


def save_chat_history(data: dict) -> None:
    save_json(CHAT_HISTORY_FILE, data)


def append_chat_message(role: str, content: str, session_id: str = "default") -> None:
    data = load_chat_history()
    sessions = data.get("sessions", [])
    session = next((s for s in sessions if s.get("id") == session_id), None)
    if session is None:
        session = {"id": session_id, "messages": []}
        sessions.append(session)
    session.setdefault("messages", []).append({"role": role, "content": content})
    data["sessions"] = sessions
    save_chat_history(data)


def get_chat_messages(session_id: str = "default") -> list:
    data = load_chat_history()
    for s in data.get("sessions", []):
        if s.get("id") == session_id:
            return s.get("messages", [])
    return []


def clear_chat_session(session_id: str = "default") -> None:
    data = load_chat_history()
    data["sessions"] = [s for s in data.get("sessions", []) if s.get("id") != session_id]
    save_chat_history(data)
