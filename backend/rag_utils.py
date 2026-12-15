
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks using dense + lexical hybrid retrieval
import math
import re
from collections import Counter

HYBRID_LEXICAL_WEIGHT = 0.35
HYBRID_ENTITY_BOOST = 4.0
ENTITY_MISMATCH_PENALTY = 0.20
COMPLETE_MATRIX_BONUS = 0.06
ENTITY_PATTERN = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)+\b")
RETRIEVAL_STOPWORDS = frozenset(
    "a an the and or of to in for on at by with without within is are was were be been being "
    "do does did can could should would may might i you he she it we they my your our their me "
    "him her us them what when where who whom how why which this that these those there here as "
    "if then than so not no yes".split()
)

# Small hospitality synonym map used only for lexical retrieval expansion.
# It bridges informal staff wording and policy wording without changing the user query
# or the generated answer prompt.
DOMAIN_QUERY_SYNONYMS = {
    "loud": ["noise", "disturbance", "quiet"],
    "noisy": ["noise", "disturbance", "quiet"],
    "midnight": ["quiet"],
    "dog": ["pet", "animal"],
    "cat": ["pet", "animal"],
    "deadline": ["late"],
    "charge": ["fee"],
    "cost": ["fee", "charge"],
    "price": ["fee", "charge"],
    "hold": ["authorization", "incidental"],
    "cancel": ["cancellation"],
    "refund": ["refundable", "credit"],
}


def _normalized_token(token: str) -> str:
    """Apply conservative suffix normalization so charged/charge and cancel/canceled align."""
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _retrieval_tokens(text: str) -> list[str]:
    tokens = []
    for token in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()):
        if token not in RETRIEVAL_STOPWORDS:
            tokens.append(_normalized_token(token))
    return tokens


def _document_key(document):
    metadata = tuple(sorted((str(k), str(v)) for k, v in document.metadata.items()))
    return (document.page_content, metadata)


def _dedupe_key(text: str) -> str:
    # Property-matrix facts are repeated across the policy PDFs in full and reduced forms.
    # Keep only the best-scoring row for each property so duplicates do not consume top-k slots.
    if "Table row — Property:" in text:
        match = re.search(r"\bASH-[A-Z]{3}\b", text, flags=re.IGNORECASE)
        if match:
            return "property-row:" + match.group(0).lower()
    # Section prefixes differ across documents even when the underlying table row is identical.
    if text.startswith("Section:") and "\n" in text:
        text = text.split("\n", 1)[1]
    return re.sub(r"\W+", " ", text.lower()).strip()


def retrieve(query: str, k: int = 2, vectorstore=None) -> list[str]:
    if vectorstore is None:
        raise ValueError("A FAISS vectorstore must be provided for retrieval.")

    all_docs = list(vectorstore.docstore._dict.values())
    if not all_docs:
        return []

    # FAISS was built with normalized embeddings and L2 distance. For unit vectors,
    # squared L2 distance d satisfies cosine_similarity = 1 - d/2.
    dense_results = vectorstore.similarity_search_with_score(query, k=len(all_docs))
    dense_scores = {}
    for document, distance in dense_results:
        cosine = max(0.0, min(1.0, 1.0 - float(distance) / 2.0))
        dense_scores[_document_key(document)] = cosine

    # BM25-style lexical scoring. This is intentionally small and local to avoid
    # adding another backend dependency for the POC deployment.
    query_tokens = _retrieval_tokens(query)
    query_term_weights = {term: 1.0 for term in set(query_tokens)}
    for token in query_tokens:
        for synonym in DOMAIN_QUERY_SYNONYMS.get(token, []):
            normalized = _normalized_token(synonym)
            if normalized not in query_term_weights:
                query_term_weights[normalized] = 0.5
    query_entities = {m.group(0).lower() for m in ENTITY_PATTERN.finditer(query)}
    doc_tokens = [_retrieval_tokens(doc.page_content) for doc in all_docs]

    document_frequency = Counter()
    for tokens in doc_tokens:
        document_frequency.update(set(tokens))

    doc_count = len(all_docs)
    average_length = sum(len(tokens) for tokens in doc_tokens) / max(1, doc_count)
    lexical_scores = []
    doc_entities_list = []

    for doc_index, tokens in enumerate(doc_tokens):
        token_counts = Counter(tokens)
        doc_length = max(1, len(tokens))
        score = 0.0
        for term, term_weight in query_term_weights.items():
            if term not in token_counts:
                continue
            df = document_frequency[term]
            idf = math.log(1 + (doc_count - df + 0.5) / (df + 0.5))
            tf = token_counts[term]
            score += term_weight * idf * (tf * 2.2) / (tf + 1.2 * (1 - 0.75 + 0.75 * doc_length / average_length))

        doc_entities = {m.group(0).lower() for m in ENTITY_PATTERN.finditer(all_docs[doc_index].page_content)}
        doc_entities_list.append(doc_entities)
        score += HYBRID_ENTITY_BOOST * len(query_entities & doc_entities)
        lexical_scores.append(score)

    max_lexical = max(lexical_scores) if lexical_scores else 0.0
    scored = []
    for idx, document in enumerate(all_docs):
        dense_score = dense_scores.get(_document_key(document), 0.0)
        lexical_score = lexical_scores[idx] / max_lexical if max_lexical else 0.0
        combined_score = (1 - HYBRID_LEXICAL_WEIGHT) * dense_score + HYBRID_LEXICAL_WEIGHT * lexical_score

        # Exact property identifiers should dominate vector similarity. Rows for
        # other properties are demoted, while neutral narrative guidance remains eligible.
        doc_entities = doc_entities_list[idx]
        if query_entities and doc_entities and not (query_entities & doc_entities):
            combined_score -= ENTITY_MISMATCH_PENALTY

        # Prefer the complete property matrix row when a reduced duplicate would
        # otherwise win by a small margin; it carries all property attributes together.
        if "check-in / out:" in document.page_content.lower():
            combined_score += COMPLETE_MATRIX_BONUS

        scored.append((combined_score, idx, document))

    scored.sort(key=lambda item: item[0], reverse=True)

    results = []
    seen = set()
    for _, _, document in scored:
        key = _dedupe_key(document.page_content)
        if key in seen:
            continue
        seen.add(key)
        results.append(document)
        if len(results) >= k:
            break

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant answering questions about AuroraStay hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or information not present in the retrieved policy information.
    3. Include all relevant information needed to answer the query completely.
    4. Do not omit important conditions, exceptions, limitations, deadlines, or property-specific details.
    5. Focus only on information directly relevant to the user's query.
    6. Do not include unrelated information from the retrieved policy information.
    7. Answer the user's specific question directly and ensure the response addresses what was asked.
    8. Keep the answer concise, clear, and easy to understand.
    9. Do not invent prices, fees, deadlines, refund rules, amenities, accessibility procedures, or property-specific details.
    10. If the information is insufficient, say:
        "The available policy documents do not contain enough information to answer this question."
        If the retrieved information conflicts, clearly mention the conflict.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
