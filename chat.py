from chatbot import (
    run_rag,
    update_conversation_summary,
)

from chat_context import ChatContext


def start_chat():

    chat_context = ChatContext(
        max_history_messages=10
    )

    print("RAG Chatbot Ready!")
    print("Type exit to quit.\n")

    while True:

        question = input("\nYou : ")

        if question.lower() == "exit":
            break

        # Run RAG
        response = run_rag(
            question,
            chat_context.chat_history,
            chat_context.conversation_summary,
        )

        answer = response["answer"]

        security_result = response.get("security", {})
        if security_result.get("blocked"):
            print("\n[Security] Request was blocked.")
            continue

        print(
            "\nAssistant :",
            answer,
        )

        print(
            "\n[Reranked Chunks] "
            f"{len(response['reranked_documents'])}"
        )

        # Store current exchange
        chat_context.add_exchange(
            question,
            answer,
        )

        # Summarize messages that have fallen out of
        # the recent-history window.
        old_messages = chat_context.get_old_messages()

        if old_messages:

            chat_context.conversation_summary = (
                update_conversation_summary(
                    chat_context.conversation_summary,
                    old_messages,
                )
            )

            chat_context.trim_history()

            print(
                "\n[Conversation summary updated]"
            )
