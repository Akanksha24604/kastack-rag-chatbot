"""
processor.py
Parses the CSV, flattens all messages into a single chronological stream,
detects topic shifts, and creates 100-message checkpoints.
Topic detection uses TF-IDF cosine similarity over a sliding window.
"""

import csv
import re
import json
import math
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional


# ── Helpers ──────────────────────────────────────────────────────────────────

def tokenize(text: str) -> List[str]:
    """Lowercase, strip punctuation, split."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [w for w in text.split() if len(w) > 2]


STOPWORDS = {
    "the","and","for","are","was","but","that","this","with","have",
    "they","you","not","just","from","what","about","like","been",
    "when","who","can","its","more","will","how","all","get","got",
    "had","her","his","him","she","him","our","out","there","their",
    "then","than","them","too","now","also","some","would","into",
    "one","two","yes","nope","yeah","okay","sure","well","very",
    "really","think","know","want","good","dont","didnt","thats",
    "your","my","me","we","he","it","is","be","to","of","a","in",
    "do","so","if","at","by","an","on","up","as","or","no","oh",
    "im","ive","i'm","i've","could","should","does","did","has","have",
    "going","make","way","time","something","much","even","come","see",
    "let","here","great","nice","love","cool","wow","hey","hi","hello",
    "thanks","thank","sure","right","that's","its","feel","said","say",
    "tell","use","lot","still","back","always","never","every","most",
    "take","keep","need","find","look","think","made","put","work","used",
    "maybe","try","bit","little","pretty","kind","day","new","old","big",
    "life","people","things","thing","years","year","long","ago","later",
    "might","any","such","each","both","few","those","these","other",
    "being","doing","going","having","making","trying","getting","looking",
    "hope","mean","actually","already","though","yet","always","often",
    "sometimes","since","because","while","where","which","whose","whom",
}


def tfidf_vector(tokens: List[str], idf: Dict[str, float]) -> Dict[str, float]:
    tf = Counter(t for t in tokens if t not in STOPWORDS)
    if not tf:
        return {}
    total = sum(tf.values())
    return {w: (c / total) * idf.get(w, 1.0) for w, c in tf.items()}


def cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    dot = sum(a[k] * b[k] for k in common)
    na = math.sqrt(sum(v**2 for v in a.values()))
    nb = math.sqrt(sum(v**2 for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


# ── Message parsing ───────────────────────────────────────────────────────────

def parse_message_line(line: str) -> Optional[Tuple[str, str]]:
    """Return (speaker, text) from 'User 1: ...' line, or None."""
    m = re.match(r"^(User\s*\d+)\s*:\s*(.+)$", line.strip())
    if m:
        return m.group(1), m.group(2).strip()
    return None


def load_all_messages(csv_path: str) -> List[Dict]:
    """
    Read every conversation row. Flatten all messages into chronological order:
    conversation index preserved as 'conv_id'.
    Returns list of {msg_id, conv_id, speaker, text, tokens}.
    """
    messages = []
    msg_id = 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for conv_id, row in enumerate(reader):
            if not row:
                continue
            conv_text = row[0]
            for line in conv_text.split("\n"):
                parsed = parse_message_line(line)
                if parsed:
                    speaker, text = parsed
                    tokens = tokenize(text)
                    messages.append({
                        "msg_id": msg_id,
                        "conv_id": conv_id,
                        "speaker": speaker,
                        "text": text,
                        "tokens": tokens,
                    })
                    msg_id += 1
    return messages


# ── IDF computation ───────────────────────────────────────────────────────────

def compute_idf(messages: List[Dict], window: int = 50) -> Dict[str, float]:
    """Compute IDF over windows of `window` messages (as pseudo-docs)."""
    doc_count: Counter = Counter()
    n_docs = 0
    for i in range(0, len(messages), window):
        chunk_tokens = set()
        for msg in messages[i : i + window]:
            chunk_tokens.update(t for t in msg["tokens"] if t not in STOPWORDS)
        for t in chunk_tokens:
            doc_count[t] += 1
        n_docs += 1
    idf = {w: math.log((n_docs + 1) / (c + 1)) + 1 for w, c in doc_count.items()}
    return idf


# ── Topic detection ───────────────────────────────────────────────────────────

WINDOW = 15          # messages for a "current topic" vector
STEP = 5             # step between comparisons
SHIFT_THRESHOLD = 0.28  # cosine similarity below this → new topic


def detect_topics(messages: List[Dict], idf: Dict[str, float]) -> List[Dict]:
    """
    Slide a window through messages. When similarity between consecutive
    windows drops below threshold, mark a topic boundary.

    Returns list of topic segments:
      {topic_id, start_msg_id, end_msg_id, messages, label}
    """
    n = len(messages)
    boundaries = [0]  # always start a topic at msg 0

    for i in range(WINDOW, n - WINDOW, STEP):
        prev_tokens = [t for m in messages[i - WINDOW : i] for t in m["tokens"]]
        curr_tokens = [t for m in messages[i : i + WINDOW] for t in m["tokens"]]
        v_prev = tfidf_vector(prev_tokens, idf)
        v_curr = tfidf_vector(curr_tokens, idf)
        sim = cosine(v_prev, v_curr)
        if sim < SHIFT_THRESHOLD:
            # Avoid adding boundary too close to previous one
            if i - boundaries[-1] >= WINDOW:
                boundaries.append(i)

    boundaries.append(n)  # sentinel

    segments = []
    for idx, start in enumerate(boundaries[:-1]):
        end = boundaries[idx + 1]
        seg_msgs = messages[start:end]
        # Extract top keywords for label
        all_tokens = [t for m in seg_msgs for t in m["tokens"] if t not in STOPWORDS]
        top_kws = [w for w, _ in Counter(all_tokens).most_common(5)]
        label = ", ".join(top_kws) if top_kws else f"Topic {idx + 1}"
        segments.append({
            "topic_id": idx + 1,
            "start_msg_id": messages[start]["msg_id"],
            "end_msg_id": messages[end - 1]["msg_id"],
            "start_idx": start,
            "end_idx": end,
            "message_count": end - start,
            "messages": seg_msgs,
            "label": label,
            "summary": "",   # filled later
        })
    return segments


# ── 100-message checkpoints ───────────────────────────────────────────────────

def build_100_checkpoints(messages: List[Dict]) -> List[Dict]:
    """Group messages into blocks of 100 for the 100-msg checkpoints."""
    checkpoints = []
    for i in range(0, len(messages), 100):
        block = messages[i : i + 100]
        checkpoints.append({
            "checkpoint_id": i // 100 + 1,
            "start_msg_id": block[0]["msg_id"],
            "end_msg_id": block[-1]["msg_id"],
            "messages": block,
            "summary": "",
        })
    return checkpoints


# ── Simple extractive summarizer ──────────────────────────────────────────────

def score_sentence(sent_tokens: List[str], tfidf: Dict[str, float]) -> float:
    return sum(tfidf.get(t, 0) for t in sent_tokens if t not in STOPWORDS)


def extractive_summary(messages: List[Dict], idf: Dict[str, float], max_sents: int = 5) -> str:
    """
    Build an extractive summary by scoring each message with TF-IDF
    and picking the top ones.
    """
    if not messages:
        return ""

    # Combine into sentences (each message = one sentence unit)
    all_tokens_flat = [t for m in messages for t in m["tokens"] if t not in STOPWORDS]
    local_tf = Counter(all_tokens_flat)
    total = sum(local_tf.values()) or 1
    local_tfidf = {w: (c / total) * idf.get(w, 1.0) for w, c in local_tf.items()}

    scored = []
    for m in messages:
        score = score_sentence(m["tokens"], local_tfidf)
        scored.append((score, m))

    scored.sort(key=lambda x: -x[0])
    top = [m for _, m in scored[:max_sents]]
    # Re-order by original position
    top.sort(key=lambda m: m["msg_id"])

    lines = [f"{m['speaker']}: {m['text']}" for m in top]
    return " | ".join(lines)


def summarize_all(segments: List[Dict], checkpoints: List[Dict], idf: Dict[str, float]):
    """Fill in summaries for both topic segments and 100-msg checkpoints."""
    for seg in segments:
        seg["summary"] = extractive_summary(seg["messages"], idf, max_sents=6)

    for cp in checkpoints:
        cp["summary"] = extractive_summary(cp["messages"], idf, max_sents=6)


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(csv_path: str) -> Dict:
    print("Loading messages...")
    messages = load_all_messages(csv_path)
    print(f"  → {len(messages)} messages from {messages[-1]['conv_id']+1} conversations")

    print("Computing IDF...")
    idf = compute_idf(messages)

    print("Detecting topic segments...")
    segments = detect_topics(messages, idf)
    print(f"  → {len(segments)} topic segments detected")

    print("Building 100-message checkpoints...")
    checkpoints = build_100_checkpoints(messages)
    print(f"  → {len(checkpoints)} checkpoints")

    print("Generating summaries...")
    summarize_all(segments, checkpoints, idf)

    print("Done.")
    return {
        "messages": messages,
        "idf": idf,
        "segments": segments,
        "checkpoints": checkpoints,
    }


if __name__ == "__main__":
    data = run_pipeline("../data/conversations.csv")
    # Quick sanity check
    print("\nFirst 3 topic segments:")
    for seg in data["segments"][:3]:
        print(f"  Topic {seg['topic_id']}: msgs {seg['start_msg_id']}–{seg['end_msg_id']} "
              f"({seg['message_count']} msgs) | Keywords: {seg['label']}")
        print(f"    Summary: {seg['summary'][:120]}...")
