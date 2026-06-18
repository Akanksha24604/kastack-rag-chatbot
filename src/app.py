"""
app.py  –  KaStack RAG Chatbot
Streamlit UI for querying the RAG system + persona data.
Run: streamlit run src/app.py
"""

import os
import sys
import json
import re
from typing import Dict, List, Any

import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))

from processor import (
    load_all_messages, compute_idf, detect_topics,
    build_100_checkpoints, summarize_all,
)
from persona import extract_persona
from retriever import RAGRetriever

# ── Paths ─────────────────────────────────────────────────────────────────────

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA_PATH = os.path.join(BASE, "data", "conversations.csv")
OUT_DIR   = os.path.join(BASE, "outputs")


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="KaStack RAG Chatbot",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  body { font-family: 'Segoe UI', sans-serif; }
  .block-container { padding-top: 1.5rem; }
  .stChatMessage { border-radius: 12px; }
  .tag { display:inline-block; background:#1e3a5f; color:#fff;
         border-radius:6px; padding:2px 8px; margin:2px; font-size:0.78rem; }
  .section-title { font-size:1.05rem; font-weight:600;
                   color:#1e3a5f; margin-top:1rem; margin-bottom:0.2rem; }
  .summary-box { background:#f0f4ff; border-left:4px solid #1e3a5f;
                  border-radius:4px; padding:10px 14px; margin:6px 0;
                  font-size:0.88rem; line-height:1.5; }
  .persona-card { background:#fff8f0; border:1px solid #f0c070;
                  border-radius:8px; padding:12px 16px; margin:6px 0; }
</style>
""", unsafe_allow_html=True)


# ── Load / cache data ─────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="⚙️ Building RAG index (one-time, ~15 seconds)…")
def load_system():
    # Run full pipeline
    messages = load_all_messages(DATA_PATH)
    idf = compute_idf(messages)
    segments = detect_topics(messages, idf)
    checkpoints = build_100_checkpoints(messages)
    summarize_all(segments, checkpoints, idf)
    persona = extract_persona(messages)
    retriever = RAGRetriever()
    retriever.build(segments, checkpoints, messages)

    # Also load pre-saved outputs for display
    report = json.load(open(os.path.join(OUT_DIR, "report.json")))

    return {
        "messages": messages,
        "segments": segments,
        "checkpoints": checkpoints,
        "persona": persona,
        "retriever": retriever,
        "report": report,
    }


sys_data = load_system()
retriever: RAGRetriever = sys_data["retriever"]
persona: Dict = sys_data["persona"]
segments: List = sys_data["segments"]
checkpoints: List = sys_data["checkpoints"]
report: Dict = sys_data["report"]


# ── Intent classifier for chatbot ─────────────────────────────────────────────

PERSONA_KEYWORDS = [
    "kind of person","type of person","personality","who is","who are",
    "tell me about","describe","character","nature","what are they like",
    "traits","style","user","person",
]
HABIT_KEYWORDS = [
    "habit","routine","sleep","eat","food","exercise","gym","run","yoga",
    "morning","night","owl","drink","coffee","daily","lifestyle","activity",
]
TALK_KEYWORDS = [
    "talk","communicate","speak","say","write","message","emoji","tone",
    "formal","casual","language","chat","word","sentence","express",
]
SUMMARY_KEYWORDS = ["summary","summaries","topic","segment","checkpoint","overview","report"]
EXAMPLE_QA = [
    ("What kind of person is this user?", "persona"),
    ("What are their habits?", "habits"),
    ("How do they talk?", "style"),
    ("What topics were discussed?", "topics"),
    ("Tell me about their personality", "persona"),
]


def classify_intent(query: str) -> str:
    q = query.lower()
    for kw in PERSONA_KEYWORDS:
        if kw in q:
            return "persona"
    for kw in HABIT_KEYWORDS:
        if kw in q:
            return "habits"
    for kw in TALK_KEYWORDS:
        if kw in q:
            return "style"
    for kw in SUMMARY_KEYWORDS:
        if kw in q:
            return "topics"
    return "rag"


# ── Answer generators ─────────────────────────────────────────────────────────

def answer_persona(persona: Dict) -> str:
    pt = persona.get("personality_traits", {})
    cs = persona.get("communication_style", {})
    hi = persona.get("hobbies_interests", [])
    pf = persona.get("personal_facts", {})

    lines = ["**👤 User Persona**\n"]

    if pt:
        lines.append("**Personality:**")
        for k, v in pt.items():
            lines.append(f"  - {k.replace('_',' ').title()}: {v}")

    if hi:
        lines.append(f"\n**Interests & Hobbies:** {', '.join(hi[:8])}")

    if pf:
        lines.append("\n**Personal Facts:**")
        for k, v in pf.items():
            if isinstance(v, list):
                lines.append(f"  - {k.replace('_',' ').title()}: {', '.join(v)}")
            else:
                lines.append(f"  - {k.replace('_',' ').title()}: {v}")

    if cs:
        lines.append(f"\n**Communication:** {cs.get('message_length','?')}, "
                     f"{cs.get('tone','?')}, {cs.get('formality','?')}")

    return "\n".join(lines)


def answer_habits(persona: Dict) -> str:
    h = persona.get("habits", {})
    lines = ["**🔄 User Habits**\n"]

    if h.get("sleep"):
        lines.append(f"**Sleep:** {', '.join(h['sleep'])}")
    if h.get("exercise"):
        lines.append(f"**Exercise:** {', '.join(h['exercise'])}")
    if h.get("food_interests"):
        lines.append(f"**Food interests:** {', '.join(h['food_interests'][:8])}")
    if h.get("coffee_drinker"):
        lines.append("☕ **Coffee drinker**")
    if h.get("drinks_alcohol"):
        lines.append("🍺 **Occasionally drinks alcohol**")
    if h.get("social_media_user"):
        lines.append("📱 **Social media user**")

    if not [k for k in h if h[k]]:
        lines.append("No strong habit signals were detected in the conversations.")

    return "\n".join(lines)


def answer_style(persona: Dict) -> str:
    cs = persona.get("communication_style", {})
    lines = ["**💬 Communication Style**\n"]

    if cs.get("message_length"):
        lines.append(f"**Message length:** {cs['message_length']} (avg {cs.get('avg_chars_per_message','?')} chars)")
    if cs.get("tone"):
        lines.append(f"**Tone:** {cs['tone']}")
    if cs.get("formality"):
        lines.append(f"**Formality:** {cs['formality']}")
    if cs.get("emoji_usage"):
        lines.append(f"**Emoji usage:** {cs['emoji_usage']}")
    if cs.get("question_ratio") is not None:
        lines.append(f"**Question ratio:** {cs['question_ratio']:.0%} of messages contain questions")
        if cs.get("asks_questions", 0) > 0:
            lines.append(f"  ({cs['asks_questions']} questions asked in total)")

    return "\n".join(lines)


def answer_topics(segments: List, checkpoints: List) -> str:
    lines = ["**📚 Topic Segments & Checkpoints**\n"]

    lines.append(f"**Total topic segments:** {len(segments)}")
    lines.append(f"**100-message checkpoints:** {len(checkpoints)}")
    lines.append("\n**First 10 topics:**")
    for seg in segments[:10]:
        lines.append(
            f"  - Topic {seg['topic_id']}: msgs {seg['start_msg_id']}–{seg['end_msg_id']} "
            f"({seg['message_count']} msgs) | **{seg['label']}**"
        )
        if seg.get("summary"):
            lines.append(f"    *{seg['summary'][:100]}...*")

    return "\n".join(lines)


def answer_rag(query: str, retriever: RAGRetriever, persona: Dict) -> str:
    retrieved = retriever.retrieve(query, top_k_topics=4, top_k_chunks=3)

    lines = [f"**🔍 RAG Answer for:** *{query}*\n"]

    # Topic results
    if retrieved["topic_results"]:
        lines.append("**Relevant Topics:**")
        for score, doc in retrieved["topic_results"]:
            lines.append(
                f"  - **Topic {doc.get('topic_id','?')}** (score {score:.2f}): "
                f"*{doc.get('label','?')}*"
            )
            if doc.get("summary"):
                lines.append(f"    {doc['summary'][:150]}...")

    # Chunk results
    if retrieved["chunk_results"]:
        lines.append("\n**Relevant Excerpts:**")
        for score, doc in retrieved["chunk_results"]:
            msgs = doc.get("raw", [])
            excerpt = " | ".join(f"{m['speaker']}: {m['text']}" for m in msgs[:3])
            lines.append(f"  *(score {score:.2f})* {excerpt[:200]}...")

    if not retrieved["topic_results"] and not retrieved["chunk_results"]:
        lines.append("No closely matching content found. Try rephrasing or asking about habits, personality, or topics.")

    return "\n".join(lines)


def generate_answer(query: str) -> str:
    intent = classify_intent(query)
    if intent == "persona":
        return answer_persona(persona)
    elif intent == "habits":
        return answer_habits(persona)
    elif intent == "style":
        return answer_style(persona)
    elif intent == "topics":
        return answer_topics(segments, checkpoints)
    else:
        return answer_rag(query, retriever, persona)


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🧠 KaStack RAG")
    st.caption("Conversation Intelligence System")
    st.divider()

    st.markdown("**📊 Dataset Stats**")
    st.metric("Total Messages", f"{report['total_messages']:,}")
    st.metric("Conversations", f"{report['total_conversations']:,}")
    st.metric("Topic Segments", f"{report['total_topics']:,}")
    st.metric("100-msg Checkpoints", f"{report['total_checkpoints']:,}")
    st.metric("Avg Topic Size", f"{report['avg_topic_size_msgs']} msgs")

    st.divider()
    st.markdown("**💡 Try asking:**")
    for q, _ in EXAMPLE_QA:
        if st.button(q, key=q, use_container_width=True):
            st.session_state.prefill = q

    st.divider()
    with st.expander("📋 Raw Persona JSON"):
        st.json(persona)

    with st.expander("📚 First 20 Topic Segments"):
        for seg in segments[:20]:
            st.markdown(
                f"**T{seg['topic_id']}** ({seg['message_count']} msgs): "
                f"`{seg['label']}`  \n"
                f"*{seg.get('summary','')[:80]}...*"
            )

    with st.expander("🗂️ First 5 Checkpoints"):
        for cp in checkpoints[:5]:
            st.markdown(
                f"**CP{cp['checkpoint_id']}** "
                f"(msgs {cp['start_msg_id']}–{cp['end_msg_id']}):  \n"
                f"*{cp.get('summary','')[:100]}...*"
            )


# ── Main chat area ────────────────────────────────────────────────────────────

st.title("💬 Conversation RAG Chatbot")
st.caption(
    "Ask about user habits, personality, communication style, or search across conversation topics."
)

# Chat history
if "messages_hist" not in st.session_state:
    st.session_state.messages_hist = [
        {
            "role": "assistant",
            "content": (
                "Hi! I'm your conversation intelligence assistant.\n\n"
                "I've analyzed **191,592 messages** across **11,001 conversations**,\n"
                "detected **12,708 topic segments**, and extracted a detailed user persona.\n\n"
                "You can ask me:\n"
                "- *What kind of person is this user?*\n"
                "- *What are their habits?*\n"
                "- *How do they talk?*\n"
                "- Or any free-text question to search the conversation data!"
            ),
        }
    ]

for msg in st.session_state.messages_hist:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle prefill from sidebar buttons
prefill = st.session_state.pop("prefill", None)

if prompt := (st.chat_input("Ask a question…") or prefill):
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages_hist.append({"role": "user", "content": prompt})

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Searching conversations…"):
            answer = generate_answer(prompt)
        st.markdown(answer)
    st.session_state.messages_hist.append({"role": "assistant", "content": answer})
