"""Graph construction and candidate-path generation.

Baseline retrievers: BM25 and TF-IDF. Both produce a fixed set of candidate
evidence paths shared by all methods, satisfying "keep the same candidate paths,
reader and retrieval budget".
"""
import re
import math
from collections import Counter
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
import networkx as nx

from common import norm, words


def tokenize(text):
    return words(text)


def build_graph(nodes):
    """Undirected graph over evidence sentences.
    Edge when two sentences share a non-trivial entity/content word.
    Edge weight = number of shared content words.
    """
    G = nx.Graph()
    keys = list(nodes.keys())
    for k in keys:
        G.add_node(k)
    toks = {k: set(tokenize(nodes[k]["text"])) for k in keys}
    stop = {"the", "a", "an", "and", "or", "of", "in", "on", "at", "to", "for",
            "with", "is", "was", "are", "were", "be", "been", "that", "this",
            "it", "its", "as", "by", "from", "he", "she", "his", "her", "they"}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            # sentences from the same paragraph are naturally linked only if they
            # share content words; we do NOT link purely by paragraph id.
            shared = (toks[a] & toks[b]) - stop
            if len(shared) >= 2:
                G.add_edge(a, b, weight=len(shared))
    return G


def score_sentences_bm25(question, nodes):
    keys = list(nodes.keys())
    corpus = [tokenize(nodes[k]["text"]) for k in keys]
    bm25 = BM25Okapi(corpus)
    q = tokenize(question)
    scores = bm25.get_scores(q)
    return {k: float(s) for k, s in zip(keys, scores)}


def score_sentences_tfidf(question, nodes):
    keys = list(nodes.keys())
    corpus = [nodes[k]["text"] for k in keys]
    vec = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    try:
        mat = vec.fit_transform(corpus + [question])
    except ValueError:
        return {k: 0.0 for k in keys}
    qv = mat[-1]
    docv = mat[:-1]
    sims = (docv @ qv.T).toarray().ravel()
    return {k: float(s) for k, s in zip(keys, sims)}


def generate_candidate_paths(question, nodes, G, scores, top_k_paths=5,
                             path_len=2, branch=4, method="bm25"):
    """Generate a fixed candidate set of evidence paths.

    A path is an ordered list of sentence nodes: starts from a high-scoring seed
    and extends along the graph to strongly connected, high-scoring neighbours.
    Paths are deduplicated. All downstream methods rank over THIS SAME set.
    """
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    seeds = [k for k, _ in ranked[:branch]]

    paths = []
    seen = set()
    for seed in seeds:
        # path of length 1
        p1 = [seed]
        k1 = tuple(p1)
        if k1 not in seen:
            seen.add(k1)
            paths.append(list(p1))
        # path of length 2
        neigh = list(G.neighbors(seed))
        neigh.sort(key=lambda k: -(scores.get(k, 0.0) + 0.05 * G[seed][k]["weight"]))
        for nb in neigh[:branch]:
            p2 = [seed, nb]
            k2 = tuple(p2)
            if k2 not in seen:
                seen.add(k2)
                paths.append(list(p2))
        # path of length 3 (two hops) for multi-hop evidence
        for nb in neigh[:2]:
            neigh2 = [x for x in G.neighbors(nb) if x != seed]
            neigh2.sort(key=lambda k: -scores.get(k, 0.0))
            for nb2 in neigh2[:2]:
                p3 = [seed, nb, nb2]
                k3 = tuple(p3)
                if k3 not in seen:
                    seen.add(k3)
                    paths.append(list(p3))

    # Rank paths by sum of node scores (the baseline ranking signal).
    paths.sort(key=lambda p: -sum(scores.get(x, 0.0) for x in p))
    return paths[:top_k_paths]
