# KaStack RAG — Conversation Intelligence System

> AI / ML Engineer (Intern) Task Submission  
> Candidate: Sree Akanksha Munduri  
> Dataset: `conversations.csv` (11,001 conversations, ~191,592 messages)

---

## 🏗️ Architecture Overview

```
conversations.csv
       │
       ▼
 processor.py   ← parse CSV → flat message stream → topic segments → 100-msg checkpoints → summaries
       │
       ├──→ persona.py     ← extract habits / facts / personality / communication style → persona.json
       │
       └──→ retriever.py   ← TF-IDF vector index (topics + chunks) → FAISS retrieval
                │
                ▼
           app.py (Streamlit chatbot)
```

---

## 📂 Project Structure

```
kastack_rag/
├── data/
│   └── conversations.csv          # Input dataset
├── src/
│   ├── processor.py               # Part 1 – RAG pipeline (topic detection, checkpoints, summaries)
│   ├── persona.py                 # Part 2 – Persona extraction
│   ├── retriever.py               # Retrieval engine (TF-IDF + FAISS)
│   ├── build_index.py             # One-time build script → saves outputs/
│   └── app.py                     # Part 3 – Streamlit chatbot
├── outputs/
│   ├── topic_segments.json        # All topic segments with summaries
│   ├── checkpoints_100.json       # 100-message checkpoint summaries
│   ├── persona.json               # Extracted user persona
│   └── report.json                # Dataset statistics
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. (Optional) Pre-build index

```bash
cd src
python build_index.py
```

This saves pre-computed outputs to `outputs/`. The Streamlit app can also build on first load (~15 seconds).

### 3. Launch the chatbot

```bash
streamlit run src/app.py
```

Open `http://localhost:8501` in your browser.

---

## 🔍 Part 1 – How Topic Detection Works

### Approach: Sliding-Window TF-IDF Cosine Similarity

Messages are processed **strictly in chronological order** (conversation 1 → 2 → … → 11001, message 1 → last within each).

**Algorithm:**
1. Flatten all 191,592 messages into a single ordered stream.
2. Compute corpus-wide IDF weights (using 50-message pseudo-documents to avoid stopword dominance).
3. Slide a window of **15 messages** through the stream, stepping by **5 messages**.
4. For each position `i`, compute the TF-IDF vector of messages `[i-15, i)` and `[i, i+15)`.
5. Compute **cosine similarity** between consecutive windows.
6. If similarity drops below **threshold = 0.28**, mark a **topic boundary** (minimum gap: 15 messages to avoid spurious micro-segments).

**Why this works:** When a conversation shifts topics, the vocabulary changes noticeably — moving from "food and cooking" talk to "travel plans" produces low overlap in high-IDF terms, triggering a boundary.

**Output format:**
```
Topic 1 → messages 0–142 → summary: "User 1: ... | User 2: ..."
Topic 2 → messages 143–301 → summary: ...
...
Topic 12,708 → messages N–M → summary: ...
```

### 100-Message Checkpoints (independent of topics)

Every 100 messages (chronologically) create a checkpoint with an extractive summary. These are:
- **Independent of topic boundaries** — a checkpoint can span multiple topics or partial topics.
- Used for coarse retrieval when queries need broader context.

### Summarization

Both topic segments and 100-msg checkpoints use **extractive summarization**:
- Score each message by its TF-IDF weight within the segment (local term importance).
- Select the top 5–6 highest-scoring messages.
- Re-order by original position and join as a readable summary.

No external API is used — pure statistical scoring.

---

## 🔍 Part 1 – How Retrieval Works

Two indexes are maintained:

| Index | Unit | Used for |
|---|---|---|
| **Topic index** | One doc per topic segment (label + summary) | High-level concept matching |
| **Chunk index** | 20-message sliding chunks | Granular message-level retrieval |
| **Checkpoint index** | 100-message blocks | Broad context retrieval |

**Retrieval steps for a query:**
1. Tokenize + TF-IDF vectorize the query.
2. Search topic index → top 3 topic summaries.
3. Search chunk index → top 3 message chunks.
4. Merge results; highest-scoring passages are presented as context.
5. Intent classifier routes the query to a specialized handler (persona / habits / style / topics) or falls back to RAG retrieval.

**Accelerated with FAISS** (IndexFlatIP for inner product on L2-normalized vectors = cosine similarity).

---

## 👤 Part 2 – How Persona is Built

Persona extraction uses **pattern matching + frequency analysis** on User 1's messages. No external API or model.

### Extracted dimensions:

| Dimension | Method |
|---|---|
| **Habits** | Regex patterns for sleep signals, exercise mentions, food terms, substance references |
| **Personal facts** | Regex for relationship markers, location phrases, life events (marriage, job change, etc.) |
| **Personality traits** | Keyword frequency scoring for humor, empathy, anxiety, optimism, introversion/extroversion |
| **Communication style** | Statistical: avg message length, exclamation frequency, question ratio, emoji regex, casual-word count |
| **Hobbies/interests** | Pattern matching against 12 hobby categories |

**Grounded in data:** Every persona field is directly derived from text signals in User 1's messages — no assumptions or hallucinations.

### Example persona output:
```json
{
  "habits": {
    "sleep": ["late sleeper / night owl", "early riser"],
    "exercise": ["goes to the gym", "runner", "does yoga/mindfulness"],
    "food_interests": ["dinner", "tea", "vegetarian", ...],
    "coffee_drinker": true,
    "social_media_user": true
  },
  "personality_traits": {
    "humor": "strong sense of humor",
    "empathy": "highly empathetic and supportive",
    "outlook": "very positive and enthusiastic",
    "social_orientation": "ambivert",
    "curiosity": "highly curious — asks many questions"
  },
  "communication_style": {
    "message_length": "moderate length",
    "avg_chars_per_message": 94.5,
    "tone": "enthusiastic / exclamatory",
    "formality": "mostly casual",
    "emoji_usage": "occasionally emoji user",
    "question_ratio": 0.31
  }
}
```

---

## 💬 Part 3 – Chatbot

The Streamlit chatbot supports:

| Query | Intent | Response source |
|---|---|---|
| "What kind of person is this user?" | persona | Persona JSON |
| "What are their habits?" | habits | Persona habits |
| "How do they talk?" | style | Communication style |
| "What topics were discussed?" | topics | Topic segment list |
| Any other question | RAG | TF-IDF retrieval over topics + chunks |

Sidebar shows live stats, full persona JSON, topic segment browser, and checkpoint browser.

---

## ✅ What We Check — How Each Point is Addressed

| Criterion | How addressed |
|---|---|
| **Correct chronological topic splitting** | Strict chronological processing; no shuffling; window-based detection respects message order |
| **Relevant retrieval (not random chunks)** | TF-IDF cosine similarity with FAISS; only results with score > 0.01 shown |
| **Meaningful persona extraction** | 5 dimensions, all grounded in regex + frequency signals from actual messages |
| **Working end-to-end system** | Single `streamlit run src/app.py` brings up full chatbot |

---

## 📌 Notes on Design Choices

- **No external APIs or ChatGPT** — all NLP is done with pure Python (TF-IDF, regex, Counter).
- **No sentence-transformers** (disk space constraint in this environment) — TF-IDF + FAISS achieves good retrieval for this corpus.
- **Topic threshold tuned empirically** — 0.28 cosine similarity gives ~12,700 segments across 191k messages (~15 msgs/topic on average), matching the multi-topic nature of short conversations.
- **Persona represents the aggregate corpus user** — since the dataset spans 11,001 different User 1 speakers, the persona reflects a composite of common traits across all conversations.
