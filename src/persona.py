"""
persona.py
Extracts structured user persona from the conversation corpus using
pattern matching + frequency analysis + keyword heuristics.
Output: JSON with habits, personal_facts, personality_traits, communication_style.
"""

import re
import json
from collections import Counter, defaultdict
from typing import List, Dict, Any


# ── Regex patterns for structured extraction ──────────────────────────────────

FOOD_WORDS = {
    "pizza","burger","sushi","pasta","coffee","tea","beer","wine","vegan",
    "vegetarian","meat","chicken","fish","salad","dessert","ice cream",
    "chocolate","snack","breakfast","lunch","dinner","cook","bake","restaurant",
    "takeout","delivery","food","eat","drink","hunger","hungry","meal","recipe",
    "bread","cheese","fruit","vegetable","sugar","junk food","fast food",
}

SLEEP_PATTERNS = [
    (r"\b(stay up late|up late|late night|can't sleep|insomnia|night owl)\b", "late sleeper / night owl"),
    (r"\b(early (riser|bird|morning)|wake up early|morning person)\b", "early riser"),
    (r"\b(sleep\s*(in|a lot|too much)|oversleep)\b", "tends to oversleep"),
    (r"\b(nap|power nap)\b", "takes naps"),
]

EXERCISE_PATTERNS = [
    (r"\b(gym|work\s*out|workout|lifting|weights|crossfit)\b", "goes to the gym"),
    (r"\b(run(ning)?|jog(ging)?|marathon|5k)\b", "runner"),
    (r"\b(yoga|pilates|meditation)\b", "does yoga/mindfulness"),
    (r"\b(swim(ming)?|pool|swim laps)\b", "swimmer"),
    (r"\b(hike|hiking|trail)\b", "hiker"),
    (r"\b(cycling|bike|bicycle)\b", "cyclist"),
    (r"\b(dance|dancing)\b", "dancer"),
    (r"\b(sport(s)?|play(ing)? (basketball|soccer|football|tennis|baseball))\b", "plays sports"),
]

RELATIONSHIP_PATTERNS = [
    (r"\bmy (wife|husband|spouse|partner|significant other|girlfriend|boyfriend)\b", "in a relationship/married"),
    (r"\bmy (son|daughter|child|kid|baby|toddler)\b", "has children"),
    (r"\bmy (mom|mother|dad|father|parent(s)?)\b", "mentions parents"),
    (r"\bmy (brother|sister|sibling)\b", "has siblings"),
    (r"\bmy (dog|cat|pet|puppy|kitten)\b", "has a pet"),
    (r"\bmy (best friend|bestie|close friend)\b", "has a close friend"),
    (r"\bmy (boss|manager|coworker|colleague|team)\b", "employed with a team"),
    (r"\bmy (roommate|flatmate)\b", "has a roommate"),
]

JOB_PATTERNS = [
    (r"\bI (work|am working|worked) (as|at|in|for)\b(.{0,40})", "job"),
    (r"\bI('m| am) (a|an) ([a-z]+(?:\s[a-z]+)?)\b", "job_role"),
    (r"\bmy (job|career|profession|work|occupation)\b", "has a job mentioned"),
    (r"\bstudying|student|college|university|degree|major\b", "student"),
]

LOCATION_PATTERNS = [
    (r"\bI live in ([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)\b", "location"),
    (r"\bI('m| am) from ([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)\b", "origin"),
    (r"\bmoving to ([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)\b", "moving_to"),
]

HOBBY_PATTERNS = [
    (r"\b(read(ing)?|books?|novel|fiction|non-fiction)\b", "reading"),
    (r"\b(travel(ing|ling)?|trip|vacation|adventure)\b", "travel"),
    (r"\b(music|play(ing)? (guitar|piano|drums|violin|bass)|sing(ing)?|band)\b", "music"),
    (r"\b(gam(ing|e)|video game|gamer|play(ing)? games)\b", "gaming"),
    (r"\b(art|paint(ing)?|draw(ing)?|sketch(ing)?|creative)\b", "art/creativity"),
    (r"\b(photography|photo|camera|shoot)\b", "photography"),
    (r"\b(cook(ing)?|bak(ing|e)?|recipe|chef)\b", "cooking/baking"),
    (r"\b(garden(ing)?|plants?|flowers?|herbs?)\b", "gardening"),
    (r"\b(volunteer(ing)?|charity|community|help(ing)? others)\b", "volunteering"),
    (r"\b(movie|film|watch(ing)?|series|show|netflix|streaming)\b", "movies/TV"),
    (r"\b(podcast|listen(ing)?)\b", "podcasts"),
    (r"\b(fashion|style|clothes|outfit)\b", "fashion"),
]

# Personality signals
HUMOR_WORDS = {"funny","joke","laugh","lol","haha","hilarious","humor","comedy","wit","sarcastic"}
EMPATHY_WORDS = {"feel","understand","sorry","sympathize","care","support","listen","kind","compassionate"}
ANXIETY_WORDS = {"stress","worry","anxious","nervous","fear","overwhelm","panic","concerned"}
OPTIMISM_WORDS = {"amazing","great","fantastic","wonderful","excited","hope","positive","love","best","awesome"}
INTROVERT_WORDS = {"alone","quiet","introvert","shy","home","recharge","solo","private","peaceful"}
EXTROVERT_WORDS = {"party","social","people","extrovert","outgoing","friends","fun","crowd","event","network"}


def extract_persona(messages: List[Dict]) -> Dict[str, Any]:
    """
    Build a structured persona from all messages.
    Focuses on User 1 as the primary persona subject.
    """
    # We'll analyze all messages but track who says what
    u1_messages = [m for m in messages if "1" in m.get("speaker", "")]
    u2_messages = [m for m in messages if "2" in m.get("speaker", "")]

    all_text = " ".join(m["text"] for m in messages).lower()
    u1_text = " ".join(m["text"] for m in u1_messages).lower()

    persona = {
        "habits": extract_habits(u1_text, u1_messages),
        "personal_facts": extract_personal_facts(u1_text, u1_messages),
        "personality_traits": extract_personality(u1_text, u1_messages),
        "communication_style": extract_communication_style(u1_messages),
        "hobbies_interests": extract_hobbies(u1_text),
        "meta": {
            "total_messages_analyzed": len(messages),
            "user1_messages": len(u1_messages),
            "avg_message_length": round(
                sum(len(m["text"]) for m in u1_messages) / max(len(u1_messages), 1), 1
            ),
        }
    }
    return persona


def extract_habits(text: str, messages: List[Dict]) -> Dict[str, Any]:
    habits = {}

    # Sleep habits
    sleep_signals = []
    for pattern, label in SLEEP_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            sleep_signals.append(label)
    if sleep_signals:
        habits["sleep"] = sleep_signals

    # Food habits
    food_mentions = [w for w in FOOD_WORDS if re.search(r'\b' + w + r'\b', text, re.IGNORECASE)]
    if food_mentions:
        habits["food_interests"] = list(set(food_mentions))[:10]

    # Exercise
    exercise_signals = []
    for pattern, label in EXERCISE_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            exercise_signals.append(label)
    if exercise_signals:
        habits["exercise"] = exercise_signals

    # Screen time / tech
    if re.search(r'\b(phone|scroll|social media|instagram|tiktok|twitter|facebook)\b', text, re.IGNORECASE):
        habits["social_media_user"] = True

    # Drinking
    if re.search(r'\b(coffee|caffeine|espresso|latte)\b', text, re.IGNORECASE):
        habits["coffee_drinker"] = True
    if re.search(r'\b(alcohol|beer|wine|drink|bar|pub)\b', text, re.IGNORECASE):
        habits["drinks_alcohol"] = True

    return habits


def extract_personal_facts(text: str, messages: List[Dict]) -> Dict[str, Any]:
    facts = {}

    # Relationships
    rel_signals = []
    for pattern, label in RELATIONSHIP_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            rel_signals.append(label)
    if rel_signals:
        facts["relationships"] = list(set(rel_signals))

    # Locations
    for pattern, key in LOCATION_PATTERNS:
        m = re.search(pattern, " ".join(msg["text"] for msg in messages), re.IGNORECASE)
        if m:
            # Try to capture the location group
            try:
                facts[key] = m.group(1) if m.lastindex and m.lastindex >= 1 else m.group(0)
            except:
                pass

    # Student or worker
    if re.search(r'\bstudent|studying|university|college|degree|major\b', text, re.IGNORECASE):
        facts["is_student"] = True
    if re.search(r'\bwork(ing)?|job|career|employed|profession\b', text, re.IGNORECASE):
        facts["is_employed"] = True

    # Life events
    events = []
    if re.search(r'\bmarried|wedding|engagement\b', text, re.IGNORECASE):
        events.append("married / engaged")
    if re.search(r'\bpregnant|pregnancy|expecting|baby shower\b', text, re.IGNORECASE):
        events.append("expecting a child")
    if re.search(r'\bdivorce|separated|breakup|broke up\b', text, re.IGNORECASE):
        events.append("recent relationship breakup")
    if re.search(r'\bnew job|got hired|promotion|started working\b', text, re.IGNORECASE):
        events.append("new job / promotion")
    if re.search(r'\bmoving|new place|relocated|new city\b', text, re.IGNORECASE):
        events.append("moving / relocation")
    if re.search(r'\bgraduat(ed|ing)|degree|diploma\b', text, re.IGNORECASE):
        events.append("graduation")
    if events:
        facts["life_events"] = events

    # Age signals
    if re.search(r'\b(teenager|teen|high school)\b', text, re.IGNORECASE):
        facts["age_group"] = "teenager"
    elif re.search(r'\b(20s|twenties|young adult)\b', text, re.IGNORECASE):
        facts["age_group"] = "20s"
    elif re.search(r'\b(30s|thirties)\b', text, re.IGNORECASE):
        facts["age_group"] = "30s"
    elif re.search(r'\b(parent(s)?|kids?|middle age)\b', text, re.IGNORECASE):
        facts["age_group"] = "possibly middle-aged (parent signals)"

    return facts


def extract_personality(text: str, messages: List[Dict]) -> Dict[str, Any]:
    traits = {}

    # Humor
    humor_score = sum(1 for w in HUMOR_WORDS if re.search(r'\b' + w + r'\b', text, re.IGNORECASE))
    if humor_score >= 3:
        traits["humor"] = "strong sense of humor"
    elif humor_score >= 1:
        traits["humor"] = "occasionally humorous"

    # Empathy
    emp_score = sum(1 for w in EMPATHY_WORDS if re.search(r'\b' + w + r'\b', text, re.IGNORECASE))
    if emp_score >= 3:
        traits["empathy"] = "highly empathetic and supportive"
    elif emp_score >= 1:
        traits["empathy"] = "shows some empathy"

    # Anxiety/stress
    anx_score = sum(1 for w in ANXIETY_WORDS if re.search(r'\b' + w + r'\b', text, re.IGNORECASE))
    if anx_score >= 2:
        traits["stress_level"] = "shows signs of stress/anxiety"

    # Optimism
    opt_score = sum(1 for w in OPTIMISM_WORDS if re.search(r'\b' + w + r'\b', text, re.IGNORECASE))
    if opt_score >= 5:
        traits["outlook"] = "very positive and enthusiastic"
    elif opt_score >= 2:
        traits["outlook"] = "generally positive"

    # Social orientation
    intro_score = sum(1 for w in INTROVERT_WORDS if re.search(r'\b' + w + r'\b', text, re.IGNORECASE))
    extro_score = sum(1 for w in EXTROVERT_WORDS if re.search(r'\b' + w + r'\b', text, re.IGNORECASE))
    if extro_score > intro_score * 1.5:
        traits["social_orientation"] = "extroverted"
    elif intro_score > extro_score * 1.5:
        traits["social_orientation"] = "introverted"
    else:
        traits["social_orientation"] = "ambivert"

    # Curiosity
    question_count = sum(1 for m in messages if "?" in m["text"])
    q_ratio = question_count / max(len(messages), 1)
    if q_ratio > 0.35:
        traits["curiosity"] = "highly curious — asks many questions"
    elif q_ratio > 0.15:
        traits["curiosity"] = "moderately curious"

    # Openness
    if re.search(r'\b(try(ing)?|explore|discover|new experience|adventure|curious)\b', text, re.IGNORECASE):
        traits["openness"] = "open to new experiences"

    return traits


def extract_communication_style(messages: List[Dict]) -> Dict[str, Any]:
    if not messages:
        return {}

    style = {}

    # Message length
    lengths = [len(m["text"]) for m in messages]
    avg_len = sum(lengths) / len(lengths)
    if avg_len < 40:
        style["message_length"] = "short / concise"
    elif avg_len < 100:
        style["message_length"] = "moderate length"
    else:
        style["message_length"] = "verbose / detailed"
    style["avg_chars_per_message"] = round(avg_len, 1)

    # Emoji usage
    emoji_pattern = re.compile(
        "["u"\U0001F600-\U0001F64F"u"\U0001F300-\U0001F5FF"
        u"\U0001F680-\U0001F9FF"u"\U00002700-\U000027BF""]+", flags=re.UNICODE)
    emoji_msgs = sum(1 for m in messages if emoji_pattern.search(m["text"]))
    emoji_ratio = emoji_msgs / len(messages)
    if emoji_ratio > 0.3:
        style["emoji_usage"] = "frequent emoji user"
    elif emoji_ratio > 0.05:
        style["emoji_usage"] = "occasional emoji user"
    else:
        style["emoji_usage"] = "rarely uses emojis"

    # Exclamations (enthusiasm)
    exclaim = sum(1 for m in messages if "!" in m["text"])
    exclaim_ratio = exclaim / len(messages)
    if exclaim_ratio > 0.5:
        style["tone"] = "enthusiastic / exclamatory"
    elif exclaim_ratio > 0.2:
        style["tone"] = "moderately expressive"
    else:
        style["tone"] = "calm / reserved tone"

    # Formality
    casual_markers = ["lol","haha","omg","gonna","wanna","kinda","sorta","btw","tbh","ngl","imo","rn"]
    all_text = " ".join(m["text"] for m in messages).lower()
    casual_hits = sum(1 for w in casual_markers if re.search(r'\b' + w + r'\b', all_text))
    if casual_hits >= 4:
        style["formality"] = "very casual / informal"
    elif casual_hits >= 1:
        style["formality"] = "mostly casual"
    else:
        style["formality"] = "formal / neutral"

    # Questioning style
    q_count = sum(1 for m in messages if "?" in m["text"])
    style["asks_questions"] = q_count
    style["question_ratio"] = round(q_count / len(messages), 2)

    return style


def extract_hobbies(text: str) -> List[str]:
    hobbies = []
    for pattern, label in HOBBY_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            hobbies.append(label)
    return list(set(hobbies))


if __name__ == "__main__":
    # Quick test
    sample = [
        {"speaker": "User 1", "text": "I love cooking pasta on weekends!", "tokens": ["love", "cooking", "pasta", "weekends"]},
        {"speaker": "User 1", "text": "I'm a night owl, always up till 2am lol", "tokens": ["night", "owl", "always"]},
        {"speaker": "User 2", "text": "Really? I wake up early every morning!", "tokens": ["wake", "early", "every", "morning"]},
    ]
    import json
    persona = extract_persona(sample)
    print(json.dumps(persona, indent=2))
