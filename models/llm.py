import json
import random

GREETINGS = {"hi", "hello", "hey", "good morning", "good evening"}


GREETING_RESPONSES = [
    "Hello! How can I help you with football?",
    "Hi! Ask me anything about football.",
    "Hey! What football question do you have?"
]


def is_greeting(text):
    t = text.lower().strip()
    if t in GREETINGS:
        return True
    return any(g in t for g in GREETINGS)


def keyword_fallback(query, data_path):
    q = query.lower()
    try:
        with open(data_path, "r") as f:
            docs = json.load(f)
    except:
        return None

    best = None
    score = 0
    for d in docs:
        txt = d["text"].lower()
        s = sum(w in txt for w in q.split())
        if s > score:
            best = d
            score = s
    return best["text"] if best else None


def answer_with_rag(query, retriever, data_path, mode="Concise", event_matrix=None):
    ql = query.lower()

    if is_greeting(ql):
        return random.choice(GREETING_RESPONSES)

    EVENT_ALIAS = {
        "pass complete": "pass_complete",
        "pass incomplete": "pass_incomplete",
        "shot on target": "shot_on_target",
        "shot off target": "shot_off_target",
        "dribble complete": "dribble_complete",
        "dribble incomplete": "dribble_incomplete",
        "tackle complete": "tackle_complete",
        "tackle incomplete": "tackle_incomplete",
        "interception": "interception",
        "goal": "goal",
        "foul": "foul",
        "penalty": "penalty"
    }

    if "how many" in ql or "count" in ql:
        for phrase, key in EVENT_ALIAS.items():
            if phrase in ql:
                if event_matrix:
                    return str(event_matrix.get(key, 0))
                return "No event data found."
    
    if "event summary" in ql:
        if not event_matrix:
            return "No event data available."
        return "\n".join(
            f"{k.replace('_', ' ').title()}: {v}"
            for k, v in event_matrix.items()
        )

    kb = keyword_fallback(query, data_path)
    if kb:
        return kb if mode == "Detailed" else kb[:350] + "..."

    hits = retriever.search(query, 5)
    if not hits:
        return "No relevant data found."

    if mode == "Concise":
        text = " ".join(h["text"] for h in hits)
        return text[:450] + "..."

    return "\n\n".join(
        f"{hit['doc_id']}:\n{hit['text']}"
        for hit in hits
    )
