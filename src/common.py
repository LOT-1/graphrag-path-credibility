import os
"""Shared configuration, data loading and text utilities.

Design principles (align with the assignment's hard constraints):
  * supporting_facts is used ONLY for verification / evaluation, never fed to the
    reader's scoring function, so no gold answer leaks into path scoring.
  * The candidate answer space is built from the retrieved paragraphs themselves,
    independent of the answer field.
  * We focus on bridge questions: their answers are entities that appear in the
    candidate paragraphs (verified: 5916/5918 bridge answers occur in the text).
    Comparison questions have yes/no answers that are not extractable this way,
    and are therefore excluded with an explicit note.
"""
import re
import random
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "hotpot_dev_distractor.parquet")
SEED = 42
N_SAMPLES = 400
TOP_K_PATHS = 5          # candidate paths kept per question (fixed Top-K budget)
MAX_ENTITIES = 40        # max candidate answers in the answer space per question
STOP_ENTITIES = {
    "the", "a", "an", "and", "or", "of", "in", "on", "at", "to", "for", "with",
    "is", "was", "are", "were", "be", "been", "his", "her", "its", "their",
    "he", "she", "it", "they", "this", "that", "these", "those", "as", "by",
    "from", "one", "two", "first", "second", "last", "new", "film", "american",
    "united", "states", "year", "years", "people", "time", "world", "game",
}


def set_seed(seed=SEED):
    random.seed(seed)


def tolist(x):
    return x.tolist() if hasattr(x, "tolist") else x


def norm(s):
    """Lowercase, strip punctuation, collapse whitespace."""
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def words(s):
    return [w for w in norm(s).split() if w]


def load_bridge_questions(n=N_SAMPLES, seed=SEED):
    """Load dev distractor, fix seed, sample n bridge questions."""
    df = pd.read_parquet(DATA_PATH)
    bridge = df[df["type"] == "bridge"].reset_index(drop=True)
    set_seed(seed)
    idx = sorted(random.sample(range(len(bridge)), min(n, len(bridge))))

    questions = []
    for i in idx:
        r = bridge.iloc[i]
        ctx = r["context"]
        titles = [str(t) for t in tolist(ctx["title"])]
        sents = [[str(s) for s in tolist(para)] for para in tolist(ctx["sentences"])]
        sf = r["supporting_facts"]
        sf_titles = [str(t) for t in tolist(sf["title"])]
        sf_ids = [int(x) for x in tolist(sf["sent_id"])]
        gold_facts = set(zip(sf_titles, sf_ids))
        questions.append({
            "id": str(r["id"]),
            "question": str(r["question"]),
            "answer": str(r["answer"]),
            "level": str(r["level"]),
            "titles": titles,
            "sents": sents,
            "gold_facts": gold_facts,
        })
    return questions


def build_nodes_and_entities(q):
    """Evidence nodes = (title, sent_id) -> sentence text.

    Candidate answer space = capitalized entity spans extracted from all
    candidate sentences, independent of the answer field.
    """
    nodes = {}
    for ti, title in enumerate(q["titles"]):
        for si, sent in enumerate(q["sents"][ti]):
            nodes[(title, si)] = {"text": sent, "title": title, "sid": si}

    ent_doc_freq = {}
    for (title, sid), nd in nodes.items():
        # Capitalized consecutive words (len 1-4), a light-weight entity extractor.
        spans = re.findall(r"\b(?:[A-Z][a-zA-Z0-9\-\']*\s+){0,3}[A-Z][a-zA-Z0-9\-\']*\b", nd["text"])
        seen = set()
        for sp in spans:
            sp = sp.strip()
            key = norm(sp)
            if not key or key in STOP_ENTITIES:
                continue
            if key in seen:
                continue
            seen.add(key)
            display = " ".join(sp.split())
            ent_doc_freq[display] = ent_doc_freq.get(display, 0) + 1

    # Drop overly generic entities (appear in > 40% of paragraphs) then take top-K
    max_df = max(2, int(0.4 * len(q["titles"])))
    ents = [(e, c) for e, c in ent_doc_freq.items() if c <= max_df]
    ents.sort(key=lambda x: (-x[1], x[0]))
    answer_space = [e for e, _ in ents[:MAX_ENTITIES]]
    # Always allow paragraph titles as candidate answers.
    for t in q["titles"]:
        if t and t not in answer_space:
            answer_space.append(t)
    return nodes, answer_space
