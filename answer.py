from openai import OpenAI
from dotenv import load_dotenv
from chromadb import PersistentClient
from litellm import completion
from pydantic import BaseModel, Field
from pathlib import Path
from tenacity import retry, wait_exponential, before_sleep_log, stop_after_attempt
from concurrent.futures import ThreadPoolExecutor
import logging
import time

load_dotenv(override=True)

# ── Logging ───────────────────────────────────────────────────────────────────
# Shows exactly which step is running, how long it takes, and when retries fire
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

MODEL = "openai/gpt-4.1-nano"

DB_NAME = str(Path(__file__).parent / "preprocessed_db")
KNOWLEDGE_BASE_PATH = Path(__file__).parent/ "knowledge-base"
SUMMARIES_PATH = Path(__file__).parent.parent / "summaries"

collection_name = "docs"
embedding_model = "text-embedding-3-large"

# Faster backoff + hard stop after 3 attempts so it never hangs for 5 min
wait = wait_exponential(multiplier=1, min=2, max=15)
RETRY_KWARGS = dict(
    wait=wait,
    stop=stop_after_attempt(3),                      # give up after 3 tries (~30s max)
    before_sleep=before_sleep_log(log, logging.WARNING),  # logs every retry attempt
    reraise=True,                                     # surface the real error instead of silently looping
)

openai = OpenAI()

chroma = PersistentClient(path=DB_NAME)
collection = chroma.get_or_create_collection(collection_name)

RETRIEVAL_K = 8
FINAL_K = 4

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
You are chatting with a user about Insurellm.
Your answer will be evaluated for accuracy, relevance and completeness, so make sure it only answers the question and fully answers it.
If you don't know the answer, say so.
For context, here are specific extracts from the Knowledge Base that might be directly relevant to the user's question:
{context}

With this context, please answer the user's question. Be accurate, relevant and complete.
"""


class Result(BaseModel):
    page_content: str
    metadata: dict


class RankOrder(BaseModel):
    order: list[int] = Field(
        description="The order of relevance of chunks, from most relevant to least relevant, by chunk id number"
    )


@retry(**RETRY_KWARGS)
def rerank(question, chunks):
    log.info(f"  [rerank] Starting — {len(chunks)} chunks to rank")
    t = time.time()

    system_prompt = """
You are a document re-ranker.
You are provided with a question and a list of relevant chunks of text from a query of a knowledge base.
The chunks are provided in the order they were retrieved; this should be approximately ordered by relevance, but you may be able to improve on that.
You must rank order the provided chunks by relevance to the question, with the most relevant chunk first.
Reply only with the list of ranked chunk ids, nothing else. Include all the chunk ids you are provided with, reranked.
"""
    user_prompt = f"The user has asked the following question:\n\n{question}\n\nOrder all the chunks of text by relevance to the question, from most relevant to least relevant. Include all the chunk ids you are provided with, reranked.\n\n"
    user_prompt += "Here are the chunks:\n\n"
    for index, chunk in enumerate(chunks):
        user_prompt += f"# CHUNK ID: {index + 1}:\n\n{chunk.page_content}\n\n"
    user_prompt += "Reply only with the list of ranked chunk ids, nothing else."

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    response = completion(model=MODEL, messages=messages, response_format=RankOrder)
    reply = response.choices[0].message.content
    order = RankOrder.model_validate_json(reply).order
    result = [chunks[i - 1] for i in order]

    log.info(f"  [rerank] Done in {time.time()-t:.2f}s")
    return result


def make_rag_messages(question, history, chunks):
    context = "\n\n".join(
        f"Extract from {chunk.metadata['source']}:\n{chunk.page_content}" for chunk in chunks
    )
    system_prompt = SYSTEM_PROMPT.format(context=context)
    return (
        [{"role": "system", "content": system_prompt}]
        + history
        + [{"role": "user", "content": question}]
    )


@retry(**RETRY_KWARGS)
def rewrite_query(question, history=[]):
    """Rewrite the user's question to surface relevant content in the Knowledge Base."""
    log.info("  [rewrite_query] Starting…")
    t = time.time()

    message = f"""
You are in a conversation with a user, answering questions about the company Insurellm.
You are about to look up information in a Knowledge Base to answer the user's question.

This is the history of your conversation so far with the user:
{history}

And this is the user's current question:
{question}

Respond only with a short, refined question that you will use to search the Knowledge Base.
It should be a VERY short specific question most likely to surface content. Focus on the question details.
IMPORTANT: Respond ONLY with the precise knowledgebase query, nothing else.
"""
    response = completion(model=MODEL, messages=[{"role": "system", "content": message}])
    result = response.choices[0].message.content
    log.info(f"  [rewrite_query] Done in {time.time()-t:.2f}s → '{result}'")
    return result


def merge_chunks(chunks, reranked):
    merged = chunks[:]
    existing = {chunk.page_content for chunk in chunks}
    for chunk in reranked:
        if chunk.page_content not in existing:
            merged.append(chunk)
            existing.add(chunk.page_content)
    return merged


def fetch_context_unranked(question):
    log.info(f"  [embed+query] Starting for: '{question[:60]}…'")
    t = time.time()
    query = openai.embeddings.create(model=embedding_model, input=[question]).data[0].embedding
    results = collection.query(query_embeddings=[query], n_results=RETRIEVAL_K)
    chunks = []
    for result in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append(Result(page_content=result[0], metadata=result[1]))
    log.info(f"  [embed+query] Done in {time.time()-t:.2f}s — {len(chunks)} chunks")
    return chunks


def fetch_context(original_question):
    log.info("[fetch_context] Starting parallel rewrite + embed…")
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=3) as pool:
        future_rewrite = pool.submit(rewrite_query, original_question)
        future_chunks1 = pool.submit(fetch_context_unranked, original_question)

        rewritten_question = future_rewrite.result()
        future_chunks2 = pool.submit(fetch_context_unranked, rewritten_question)

        chunks1 = future_chunks1.result()
        chunks2 = future_chunks2.result()

    log.info(f"[fetch_context] Retrieval done in {time.time()-t0:.2f}s — merging chunks…")
    chunks = merge_chunks(chunks1, chunks2)
    log.info(f"[fetch_context] Merged to {len(chunks)} chunks, starting rerank…")

    reranked = rerank(original_question, chunks)
    log.info(f"[fetch_context] Total fetch_context time: {time.time()-t0:.2f}s")
    return reranked[:FINAL_K]


@retry(**RETRY_KWARGS)
def answer_question(question: str, history: list[dict] = []) -> tuple[str, list]:
    """Answer a question using RAG and return the answer and the retrieved context."""
    log.info(f"\n{'='*60}")
    log.info(f"[answer_question] Q: '{question}'")
    t0 = time.time()

    chunks = fetch_context(question)

    log.info("[answer_question] Generating final answer…")
    t = time.time()
    messages = make_rag_messages(question, history, chunks)
    response = completion(model=MODEL, messages=messages)
    answer = response.choices[0].message.content
    log.info(f"[answer_question] LLM answer done in {time.time()-t:.2f}s")
    log.info(f"[answer_question] TOTAL time: {time.time()-t0:.2f}s")
    log.info(f"{'='*60}\n")

    return answer, chunks