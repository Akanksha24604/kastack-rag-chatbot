"""
build_index.py
Run this once to process the CSV, build the topic/checkpoint structure,
extract the persona, and save everything to outputs/ for the chatbot to load.
"""

import os
import sys
import json
import time

# Allow running from project root
sys.path.insert(0, os.path.dirname(__file__))

from processor import run_pipeline
from persona import extract_persona
from retriever import RAGRetriever

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "conversations.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def serialize_segment(seg):
    """Remove raw messages (too large) before saving to JSON."""
    return {
        "topic_id": seg["topic_id"],
        "start_msg_id": seg["start_msg_id"],
        "end_msg_id": seg["end_msg_id"],
        "start_idx": seg["start_idx"],
        "end_idx": seg["end_idx"],
        "message_count": seg["message_count"],
        "label": seg["label"],
        "summary": seg["summary"],
    }


def serialize_checkpoint(cp):
    return {
        "checkpoint_id": cp["checkpoint_id"],
        "start_msg_id": cp["start_msg_id"],
        "end_msg_id": cp["end_msg_id"],
        "summary": cp["summary"],
    }


def main():
    t0 = time.time()

    # Step 1: Process CSV
    data = run_pipeline(DATA_PATH)
    messages = data["messages"]
    segments = data["segments"]
    checkpoints = data["checkpoints"]
    idf = data["idf"]

    # Step 2: Extract Persona
    print("\nExtracting user persona...")
    persona = extract_persona(messages)
    print(f"  → Persona extracted: {list(persona.keys())}")

    # Step 3: Build retrieval index (in-memory; save metadata for inspection)
    print("\nBuilding retrieval index...")
    retriever = RAGRetriever()
    retriever.build(segments, checkpoints, messages)
    print("  → Index built.")

    # Step 4: Save outputs
    print("\nSaving outputs...")

    # Topic segments (without raw messages to keep file small)
    seg_out = [serialize_segment(s) for s in segments]
    with open(os.path.join(OUT_DIR, "topic_segments.json"), "w") as f:
        json.dump(seg_out, f, indent=2)
    print(f"  → topic_segments.json ({len(seg_out)} topics)")

    # 100-message checkpoints
    cp_out = [serialize_checkpoint(c) for c in checkpoints]
    with open(os.path.join(OUT_DIR, "checkpoints_100.json"), "w") as f:
        json.dump(cp_out, f, indent=2)
    print(f"  → checkpoints_100.json ({len(cp_out)} checkpoints)")

    # Persona
    with open(os.path.join(OUT_DIR, "persona.json"), "w") as f:
        json.dump(persona, f, indent=2)
    print("  → persona.json")

    # Save a summary report
    report = {
        "total_messages": len(messages),
        "total_conversations": messages[-1]["conv_id"] + 1 if messages else 0,
        "total_topics": len(segments),
        "total_checkpoints": len(checkpoints),
        "avg_topic_size_msgs": round(sum(s["message_count"] for s in segments) / max(len(segments), 1), 1),
    }
    with open(os.path.join(OUT_DIR, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("  → report.json")

    elapsed = time.time() - t0
    print(f"\n✅ Build complete in {elapsed:.1f}s")
    print(f"   Topics: {len(segments)}")
    print(f"   Checkpoints: {len(checkpoints)}")
    print(f"   Messages: {len(messages)}")
    print(f"\nPersona preview:")
    print(json.dumps(persona, indent=2)[:600], "...")


if __name__ == "__main__":
    main()
