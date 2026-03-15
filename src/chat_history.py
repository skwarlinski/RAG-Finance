from typing import List, Dict, Any
import json
import os
from datetime import datetime


class ChatHistory:
    def __init__(self):
        self.messages: List[Dict[str, Any]] = []

    def add_message(self, role: str, content: str, sources: List[Dict] = None):
        msg = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        }
        if sources:
            msg["sources"] = sources
        self.messages.append(msg)

    def get_messages(self) -> List[Dict]:
        return self.messages

    def clear(self):
        self.messages = []

    def to_json(self) -> str:
        return json.dumps(self.messages, ensure_ascii=False, indent=2)

    def export_filename(self) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"chat_history_{ts}.json"
