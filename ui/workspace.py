"""Keep the active library, conversation and scope in session state."""

from dataclasses import dataclass, field

from history import Conversation, History, Turn


@dataclass
class Workspace:
    history: History
    active: Conversation | None = None
    revision: int = 0
    scope: list[str] = field(default_factory=list)

    viewer: tuple[str, str | None] | None = None

    def switch(self, target: Conversation | None = None) -> None:
        self.viewer = None
        self.active = target
        self.revision += 1
        self.scope = [d.id for d in target.documents] if target else []

    def restore(self, chat_id: int) -> None:
        self.switch(self.history.load(chat_id))

    def remove(self, doc_id: str | None) -> None:
        self.history.remove(self.active.id, doc_id)
        self.restore(self.active.id)

    def append(self, turn: Turn) -> None:
        if self.active:
            self.history.append(self.active.id, turn)
            self.active.turns.append(turn)

    def clear(self) -> None:
        if self.active:
            self.history.clear(self.active.id)
            self.active.turns.clear()

    def delete(self, chat_id: int) -> None:
        self.history.delete(chat_id)
        if self.active and self.active.id == chat_id:
            self.switch()
