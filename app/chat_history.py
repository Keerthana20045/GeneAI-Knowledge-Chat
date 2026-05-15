from typing import Dict, List


class ChatHistoryManager:
    def __init__(self):
        self.sessions: Dict[str, List[Dict[str, str]]] = {}

    def get_history(self, session_id: str) -> List[Dict[str, str]]:
        return self.sessions.setdefault(session_id, [])

    def add_message(self, session_id: str, role: str, content: str) -> None:
        self.get_history(session_id).append({"role": role, "content": content})

    def reset(self, session_id: str) -> None:
        self.sessions[session_id] = []
