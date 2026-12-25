from langchain_core.messages import BaseMessage


class ChatContext:
    """
    Stores conversation memory for one chat session.

    - conversation_summary: long-term compressed memory
    - chat_history: recent exact messages for query rewriting
    """

    def __init__(self, max_history_messages: int = 10):
        self.conversation_summary = ""
        self.chat_history: list[BaseMessage] = []
        self.max_history_messages = max_history_messages

    def add_exchange(self, question: str, answer: str):
        from langchain_core.messages import HumanMessage, AIMessage

        self.chat_history.extend([
            HumanMessage(content=question),
            AIMessage(content=answer),
        ])

    def get_old_messages(self) -> list[BaseMessage]:
        if len(self.chat_history) <= self.max_history_messages:
            return []

        return self.chat_history[:-self.max_history_messages]

    def trim_history(self):
        if len(self.chat_history) > self.max_history_messages:
            self.chat_history = self.chat_history[
                -self.max_history_messages:
            ]
