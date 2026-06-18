"""
retriever.py
Builds a TF-IDF vector index over topic summaries + message chunks.
Retrieval: given a query, find the top-k most relevant topic summaries
and message chunks, then combine for RAG answer generation.
"""

import math
import re
import numpy as np
from collections import Counter
from typing import List, Dict, Tuple, Any

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


STOPWORDS = {
    "the","and","for","are","was","but","that","this","with","have",
    "they","you","not","just","from","what","about","like","been",
    "when","who","can","its","more","will","how","all","get","got",
    "had","her","his","him","she","our","out","there","their","then",
    "than","them","too","now","also","some","would","into","one","two",
    "yes","yeah","okay","sure","well","very","really","think","know",
    "want","good","dont","didnt","thats","your","my","me","we","he",
    "it","is","be","to","of","a","in","do","so","if","at","by","an",
    "on","up","as","or","no","oh","im","ive","could","should","does",
    "did","has","have","going","make","way","time","feel","said","say",
}


def tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [w for w in text.split() if len(w) > 2 and w not in STOPWORDS]


class TFIDFIndex:
    """
    Lightweight TF-IDF vector index with optional FAISS acceleration.
    Falls back to numpy dot products if FAISS is unavailable.
    """

    def __init__(self):
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray = None
        self.matrix: np.ndarray = None   # shape: (n_docs, vocab_size)
        self.docs: List[Dict] = []       # raw doc metadata

    def _tfidf_row(self, tokens: List[str]) -> np.ndarray:
        tf = Counter(tokens)
        total = max(sum(tf.values()), 1)
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        for w, c in tf.items():
            if w in self.vocab:
                vec[self.vocab[w]] = (c / total) * self.idf[self.vocab[w]]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def build(self, documents: List[Dict], text_key: str = "text"):
        """
        documents: list of dicts, each with at least text_key.
        """
        self.docs = documents

        # Build vocab
        token_docs = []
        doc_freq: Counter = Counter()
        for doc in documents:
            tokens = tokenize(doc[text_key])
            token_docs.append(tokens)
            doc_freq.update(set(tokens))

        # Filter very rare and very common terms
        n = len(documents)
        self.vocab = {
            w: i for i, (w, _) in enumerate(
                (w, df) for w, df in doc_freq.most_common()
                if 2 <= df <= n * 0.85
            )
        }

        # Compute IDF
        self.idf = np.array([
            math.log((n + 1) / (doc_freq[w] + 1)) + 1
            for w in self.vocab
        ], dtype=np.float32)

        # Build matrix
        self.matrix = np.zeros((n, len(self.vocab)), dtype=np.float32)
        for i, tokens in enumerate(token_docs):
            tf = Counter(tokens)
            total = max(sum(tf.values()), 1)
            for w, c in tf.items():
                if w in self.vocab:
                    j = self.vocab[w]
                    self.matrix[i, j] = (c / total) * self.idf[j]

        # L2-normalize rows
        norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        self.matrix = self.matrix / norms

        # Build FAISS index if available
        if FAISS_AVAILABLE and len(self.vocab) > 0:
            self._faiss_index = faiss.IndexFlatIP(len(self.vocab))
            self._faiss_index.add(self.matrix)
        else:
            self._faiss_index = None

    def query(self, query_text: str, top_k: int = 5) -> List[Tuple[float, Dict]]:
        if not self.vocab:
            return []
        q_vec = self._tfidf_row(tokenize(query_text)).reshape(1, -1)

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q_vec, min(top_k, len(self.docs)))
            results = [(float(scores[0][i]), self.docs[indices[0][i]])
                       for i in range(len(indices[0])) if indices[0][i] >= 0]
        else:
            sims = (self.matrix @ q_vec.T).flatten()
            top_idx = np.argsort(-sims)[:top_k]
            results = [(float(sims[i]), self.docs[i]) for i in top_idx]

        return [(s, d) for s, d in results if s > 0.01]


class RAGRetriever:
    """
    Combines a topic-summary index and a message-chunk index.
    Retrieval merges both for richer context.
    """

    def __init__(self):
        self.topic_index = TFIDFIndex()
        self.chunk_index = TFIDFIndex()
        self.checkpoint_index = TFIDFIndex()

    def build(self, segments: List[Dict], checkpoints: List[Dict], messages: List[Dict]):
        # Topic summary index
        topic_docs = [
            {
                "text": f"{seg['label']} {seg['summary']}",
                "topic_id": seg["topic_id"],
                "label": seg["label"],
                "summary": seg["summary"],
                "start_msg_id": seg["start_msg_id"],
                "end_msg_id": seg["end_msg_id"],
                "msg_count": seg["message_count"],
            }
            for seg in segments if seg["summary"]
        ]
        self.topic_index.build(topic_docs)

        # 100-message checkpoint index
        cp_docs = [
            {
                "text": cp["summary"],
                "checkpoint_id": cp["checkpoint_id"],
                "summary": cp["summary"],
                "start_msg_id": cp["start_msg_id"],
                "end_msg_id": cp["end_msg_id"],
            }
            for cp in checkpoints if cp["summary"]
        ]
        self.checkpoint_index.build(cp_docs)

        # Message chunk index (chunks of 20 msgs for granular retrieval)
        chunks = []
        for i in range(0, len(messages), 20):
            block = messages[i : i + 20]
            chunk_text = " ".join(m["text"] for m in block)
            chunks.append({
                "text": chunk_text,
                "chunk_id": i // 20,
                "start_msg_id": block[0]["msg_id"],
                "end_msg_id": block[-1]["msg_id"],
                "raw": block,
            })
        self.chunk_index.build(chunks)

    def retrieve(self, query: str, top_k_topics: int = 3, top_k_chunks: int = 3) -> Dict[str, Any]:
        topic_results = self.topic_index.query(query, top_k=top_k_topics)
        chunk_results = self.chunk_index.query(query, top_k=top_k_chunks)
        checkpoint_results = self.checkpoint_index.query(query, top_k=2)

        return {
            "topic_results": topic_results,
            "chunk_results": chunk_results,
            "checkpoint_results": checkpoint_results,
        }

    def generate_answer(self, query: str, persona: Dict = None) -> str:
        """
        Assemble context from retrieval and produce a coherent answer.
        Uses the retrieved summaries + chunks as context.
        """
        retrieved = self.retrieve(query)

        context_parts = []

        # Topic summaries
        if retrieved["topic_results"]:
            context_parts.append("=== Relevant Topic Summaries ===")
            for score, doc in retrieved["topic_results"]:
                context_parts.append(
                    f"Topic {doc.get('topic_id', '?')} (relevance {score:.2f}): {doc['summary']}"
                )

        # Message chunks
        if retrieved["chunk_results"]:
            context_parts.append("\n=== Relevant Message Excerpts ===")
            for score, doc in retrieved["chunk_results"]:
                # Show a few representative lines from the chunk
                msgs = doc.get("raw", [])
                excerpt = " | ".join(f"{m['speaker']}: {m['text']}" for m in msgs[:4])
                context_parts.append(
                    f"(relevance {score:.2f}) {excerpt[:300]}..."
                )

        # Persona context if available
        if persona:
            context_parts.append("\n=== User Persona Data ===")
            context_parts.append(_format_persona_brief(persona))

        if not context_parts:
            return "I couldn't find relevant information in the conversation data for that query."

        return "\n".join(context_parts)


def _format_persona_brief(persona: Dict) -> str:
    lines = []
    if persona.get("habits"):
        h = persona["habits"]
        if h.get("sleep"):
            lines.append(f"Sleep: {', '.join(h['sleep'])}")
        if h.get("exercise"):
            lines.append(f"Exercise: {', '.join(h['exercise'])}")
        if h.get("food_interests"):
            lines.append(f"Food interests: {', '.join(h['food_interests'][:5])}")
    if persona.get("personality_traits"):
        pt = persona["personality_traits"]
        traits = [f"{k}: {v}" for k, v in pt.items()]
        lines.append(f"Personality: {'; '.join(traits)}")
    if persona.get("communication_style"):
        cs = persona["communication_style"]
        lines.append(f"Comm style: {cs.get('message_length','?')}, {cs.get('tone','?')}, {cs.get('formality','?')}")
    if persona.get("hobbies_interests"):
        lines.append(f"Hobbies: {', '.join(persona['hobbies_interests'][:6])}")
    return "\n".join(lines)
