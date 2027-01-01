import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from langchain_core.output_parsers import StrOutputParser
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from llm import make_llm
from prompts import contextualize_prompt, qa_prompt
from classifier import classify_query
from query_generator import generate_queries
from vectorstore import hybrid_search, retrieve_multi_query
from reranker import rerank_documents
from security.query_guard import guard_query
from logging_config import get_logger, new_request_id, clear_request_id, timed_stage, log_metric

logger = get_logger("rag.chatbot")

# Phase 2 is deliberately adaptive. The old pipeline always performed six
# retrievals, classification, query expansion and reranking. Most questions do
# not need all of those operations.
RERANK_CANDIDATES = max(1, int(os.getenv("RAG_RERANK_CANDIDATES", "20")))
FINAL_CONTEXT_K = max(1, int(os.getenv("RAG_CONTEXT_K", "8")))
INITIAL_VECTOR_K = max(1, int(os.getenv("RAG_INITIAL_VECTOR_K", "10")))
INITIAL_BM25_K = max(1, int(os.getenv("RAG_INITIAL_BM25_K", "10")))
EXPANDED_VECTOR_K = max(1, int(os.getenv("RAG_EXPANDED_VECTOR_K", "10")))
EXPANDED_BM25_K = max(1, int(os.getenv("RAG_EXPANDED_BM25_K", "10")))
MAX_EXPANDED_QUERIES = max(1, int(os.getenv("RAG_MAX_EXPANDED_QUERIES", "4")))

# Phase 3 uses explicit vector/BM25 agreement as a retrieval-quality signal.
# This is more stable than relying only on a single RRF score.
STRONG_MIN_CANDIDATES = max(1, int(os.getenv("RAG_STRONG_MIN_CANDIDATES", "12")))
STRONG_MIN_OVERLAP = max(0, int(os.getenv("RAG_STRONG_MIN_OVERLAP", "3")))
STRONG_MIN_RRF_SCORE = float(os.getenv("RAG_STRONG_MIN_RRF_SCORE", "0.025"))
SKIP_RERANK_ON_STRONG_FINAL = os.getenv("RAG_SKIP_RERANK_ON_STRONG_FINAL", "true").lower() in {
    "1", "true", "yes", "on"
}

# Classification is retained as a feature, but it no longer sits on the
# critical path. It runs concurrently with the first retrieval and can later
# be used for routing/filtering without adding its full latency to retrieval.
ENABLE_CLASSIFICATION = os.getenv("RAG_ENABLE_CLASSIFICATION", "true").lower() in {
    "1", "true", "yes", "on"
}

llm = make_llm()

contextualize_chain = contextualize_prompt | llm | StrOutputParser()


def contextualize_question(question: str, chat_history: list, conversation_summary: str = "") -> str:
    if not chat_history and not conversation_summary:
        return question
    result = contextualize_chain.invoke({
        "input": question,
        "chat_history": chat_history,
        "conversation_summary": conversation_summary,
    })
    return result.strip()


SUMMARY_PROMPT = """
You maintain long-term memory for a RAG chatbot.

Update the existing conversation summary using the conversation messages below.
Keep only information that could help understand future questions.
Preserve topics, important entities and terminology, important references,
facts already established, relationships between topics, and the user's
current area of discussion.

Do not invent information. Do not answer any question.
Return ONLY the updated summary.

EXISTING SUMMARY:
{summary}

CONVERSATION TO INCORPORATE:
{conversation}
"""

summary_chain = llm | StrOutputParser()


def update_conversation_summary(conversation_summary: str, messages: list) -> str:
    if not messages:
        return conversation_summary

    conversation = "\n".join(
        f"{message.type.upper()}: {message.content}"
        for message in messages
    )

    prompt = SUMMARY_PROMPT.format(
        summary=conversation_summary or "No existing summary.",
        conversation=conversation,
    )
    return summary_chain.invoke(prompt).strip()


document_chain = create_stuff_documents_chain(llm, qa_prompt)


@dataclass
class RetrievalDecision:
    queries: list[str]
    documents: list
    expanded: bool
    reason: str


def _retrieval_quality(documents: list) -> tuple[bool, float, int, int]:
    if not documents:
        return False, 0.0, 0, 0

    top_score = float(documents[0].metadata.get("rrf_score", 0.0) or 0.0)
    count = len(documents)

    # hybrid_search stores the same overlap count on every fused document.
    # For expanded retrieval, the multi-query RRF output may contain documents
    # from several searches, so use the maximum diagnostic value available.
    overlap = max(
        int(document.metadata.get("retrieval_overlap_count", 0) or 0)
        for document in documents
    )

    strong = (
        count >= STRONG_MIN_CANDIDATES
        and (overlap >= STRONG_MIN_OVERLAP or top_score >= STRONG_MIN_RRF_SCORE)
    )
    return strong, top_score, count, overlap


def _generate_expanded_queries(standalone_question: str) -> list[str]:
    queries = generate_queries(standalone_question)
    queries = [str(q).strip() for q in queries if str(q).strip()]

    # Always include the original question so expansion cannot accidentally
    # discard the highest-value exact formulation.
    combined = [standalone_question.strip(), *queries]

    unique = []
    seen = set()
    for query in combined:
        key = query.casefold()
        if key in seen:
            continue
        seen.add(key)
        unique.append(query)
        if len(unique) >= MAX_EXPANDED_QUERIES:
            break
    return unique


def _initial_retrieve(standalone_question: str, search=hybrid_search):
    # Single-query fast path: avoid the multi-query executor and second RRF
    # layer when no expansion is needed.
    return search(
        standalone_question,
        vector_k=INITIAL_VECTOR_K,
        bm25_k=INITIAL_BM25_K,
    )


def adaptive_retrieve(standalone_question: str, search=hybrid_search) -> RetrievalDecision:
    """Run one retrieval first; expand only when retrieval quality is weak."""
    with timed_stage(logger, "initial_retrieval", query_count=1):
        initial_documents = _initial_retrieve(standalone_question, search)

    strong, top_score, count, overlap = _retrieval_quality(initial_documents)
    log_metric(
        logger,
        "initial_retrieval_quality",
        candidate_count=count,
        top_rrf_score=round(top_score, 6),
        overlap_count=overlap,
        strong=strong,
    )

    if strong:
        return RetrievalDecision(
            queries=[standalone_question],
            documents=initial_documents,
            expanded=False,
            reason="strong_initial_retrieval",
        )

    with timed_stage(logger, "query_generation"):
        expanded_queries = _generate_expanded_queries(standalone_question)

    log_metric(
        logger,
        "query_generation_result",
        query_count=len(expanded_queries),
        expanded=True,
    )

    with timed_stage(logger, "expanded_retrieval", query_count=len(expanded_queries)):
        documents = retrieve_multi_query(
            expanded_queries,
            vector_k=EXPANDED_VECTOR_K,
            bm25_k=EXPANDED_BM25_K,
            search=search,
        )

    return RetrievalDecision(
        queries=expanded_queries,
        documents=documents,
        expanded=True,
        reason=(
            "initial_retrieval_weak"
            if initial_documents
            else "initial_retrieval_empty"
        ),
    )


def _classify(standalone_question: str):
    if not ENABLE_CLASSIFICATION:
        return None
    return classify_query(standalone_question)


def run_rag(
    question: str,
    chat_history: list,
    conversation_summary: str = "",
    search=hybrid_search,
):
    """Answer a question. Pass another search to use an index of your own."""
    request_id = new_request_id()
    request_start = time.perf_counter()

    logger.info(
        "rag_request_start question_chars=%d history_messages=%d summary_chars=%d",
        len(question or ""),
        len(chat_history or []),
        len(conversation_summary or ""),
    )

    try:
        # --------------------------------------------------
        # 0. Security boundary — raw user input
        # --------------------------------------------------
        with timed_stage(logger, "security_raw_query"):
            security_result = guard_query(question)

        if security_result.get("blocked"):
            return _blocked_response(
                "I can't process that request because it was flagged by the security system.",
                question,
                conversation_summary,
                security_result,
            )

        # --------------------------------------------------
        # 1. Contextualization
        # --------------------------------------------------
        with timed_stage(logger, "contextualization"):
            standalone_question = contextualize_question(
                question,
                chat_history,
                conversation_summary,
            )

        # The raw question and standalone question are identical for the
        # common no-history case. Avoid paying for the second security call.
        needs_second_security_check = standalone_question.strip() != question.strip()

        if needs_second_security_check:
            with timed_stage(logger, "security_contextualized_query"):
                standalone_security = guard_query(standalone_question)
        else:
            standalone_security = security_result
            log_metric(logger, "security_contextualized_query_skipped", reason="unchanged_question")

        if standalone_security.get("blocked"):
            return _blocked_response(
                "I can't process that request because the contextualized query was flagged by the security system.",
                standalone_question,
                conversation_summary,
                standalone_security,
            )

        print("\n[Standalone Query]")
        print(standalone_question)

        # --------------------------------------------------
        # 2. Classification + first retrieval run concurrently
        # --------------------------------------------------
        # Retrieval no longer waits for classification because the current
        # vectorstore does not require classification to execute its search.
        with ThreadPoolExecutor(max_workers=2) as executor:
            classification_future = (
                executor.submit(_classify, standalone_question)
                if ENABLE_CLASSIFICATION
                else None
            )
            retrieval_future = executor.submit(adaptive_retrieve, standalone_question, search)

            if classification_future is not None:
                with timed_stage(logger, "classification", concurrent=True):
                    classification = classification_future.result()
            else:
                classification = None

            retrieval_decision = retrieval_future.result()

        if classification is not None:
            print("\n[Query Classification]")
            print(f"Type       : {classification.type}")
            print(f"Department : {classification.department}")
            print(f"Multiple sources : {classification.needs_multiple_sources}")

        queries = retrieval_decision.queries
        documents = retrieval_decision.documents

        log_metric(
            logger,
            "retrieval_result",
            retrieved_candidates=len(documents),
            query_count=len(queries),
            expanded=retrieval_decision.expanded,
            decision_reason=retrieval_decision.reason,
        )

        print(f"\n[Retrieval] queries={len(queries)} expanded={retrieval_decision.expanded}")
        print(f"[Retrieved Candidates] {len(documents)}")

        # --------------------------------------------------
        # 3. Adaptive reranking
        # --------------------------------------------------
        # Strong hybrid retrieval already has lexical + semantic agreement.
        # In that case use the top context directly. Otherwise invoke the
        # expensive reranker on the bounded candidate set.
        strong_final, top_rrf, final_count, final_overlap = _retrieval_quality(documents)
        skip_rerank = SKIP_RERANK_ON_STRONG_FINAL and strong_final

        if skip_rerank:
            rerank_candidates = documents[:FINAL_CONTEXT_K]
            reranked_documents = rerank_candidates
            log_metric(
                logger,
                "reranking_skipped",
                reason=(
                    "strong_initial_retrieval"
                    if not retrieval_decision.expanded
                    else "strong_expanded_retrieval"
                ),
                top_rrf_score=round(top_rrf, 6),
                candidate_count=final_count,
                overlap_count=final_overlap,
                context_count=len(reranked_documents),
            )
        else:
            rerank_candidates = documents[:RERANK_CANDIDATES]
            log_metric(
                logger,
                "rerank_input",
                retrieved_candidates=len(documents),
                candidate_count=len(rerank_candidates),
                candidate_limit=RERANK_CANDIDATES,
            )

            with timed_stage(
                logger,
                "reranking",
                candidate_count=len(rerank_candidates),
                retrieved_candidates=len(documents),
                top_k=FINAL_CONTEXT_K,
            ):
                reranked_documents = rerank_documents(
                    standalone_question,
                    rerank_candidates,
                    top_k=FINAL_CONTEXT_K,
                )

        log_metric(
            logger,
            "reranking_result",
            reranked_count=len(reranked_documents),
            skipped=skip_rerank,
        )

        # --------------------------------------------------
        # 4. Final answer generation
        # --------------------------------------------------
        with timed_stage(
            logger,
            "answer_generation",
            context_count=len(reranked_documents),
        ):
            answer = document_chain.invoke({
                "input": standalone_question,
                "context": reranked_documents,
            })

        if not answer.strip():
            # A model's own safety check can stop an answer before any text.
            answer = "The model did not give an answer to this question. Try rephrasing it."

        total_ms = (time.perf_counter() - request_start) * 1000
        log_metric(
            logger,
            "rag_request_complete",
            total_duration_ms=round(total_ms, 2),
            query_count=len(queries),
            retrieved_candidates=len(documents),
            rerank_candidates=len(rerank_candidates),
            reranked_documents=len(reranked_documents),
            expanded=retrieval_decision.expanded,
            retrieval_quality_strong=strong_final,
            retrieval_overlap_count=final_overlap,
            reranking_skipped=skip_rerank,
        )
        logger.info("rag_request_end total_duration_ms=%.2f", total_ms)

        return {
            "answer": answer,
            "classification": classification,
            "queries": queries,
            "retrieved_documents": documents,
            "reranked_documents": reranked_documents,
            "standalone_question": standalone_question,
            "conversation_summary": conversation_summary,
            "security": {
                "input": security_result,
                "standalone": standalone_security,
            },
            "performance": {
                "adaptive_retrieval": True,
                "phase": 3,
                "retrieval_expanded": retrieval_decision.expanded,
                "reranking_skipped": skip_rerank,
                "rerank_candidates": len(rerank_candidates),
                "context_count": len(reranked_documents),
            },
        }

    finally:
        clear_request_id()


def _blocked_response(answer: str, standalone_question: str, conversation_summary: str, security_result: dict):
    print("\n[Security] Query blocked.")
    print(f"[Security] {security_result.get('reason', 'Blocked by security policy.')}")
    return {
        "answer": answer,
        "classification": None,
        "queries": [],
        "retrieved_documents": [],
        "reranked_documents": [],
        "standalone_question": standalone_question,
        "conversation_summary": conversation_summary,
        "security": security_result,
        "performance": {"adaptive_retrieval": True, "phase": 3},
    }
