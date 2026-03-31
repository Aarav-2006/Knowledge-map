import json
import csv
from collections import defaultdict
from itertools import combinations

from sentence_transformers import SentenceTransformer, util

NODES_FILE = "nodes.jsonl"
EDGES_FILE = "semantic_edges.jsonl"
OUTPUT_FILE = "final similarity.csv"

TOP_K_MATCHES = 5

model = SentenceTransformer("all-MiniLM-L6-v2")

nodes = {}
course_nodes = {}
concept_nodes = {}

# -------------------------
# LOAD NODES
# -------------------------
with open(NODES_FILE, "r", encoding="utf-8") as f:
    for line in f:
        node = json.loads(line)
        nodes[node["id"]] = node

        if node["type"] == "course":
            course_nodes[node["id"]] = node

        elif node["type"] == "concept":
            concept_nodes[node["id"]] = node

course_concepts = defaultdict(set)

with open(EDGES_FILE, "r", encoding="utf-8") as f:
    for line in f:
        edge = json.loads(line)

        src = edge["source"]
        tgt = edge["target"]

        if src not in nodes or tgt not in nodes:
            continue

        if nodes[src]["type"] == "course" and nodes[tgt]["type"] == "concept":
            course_concepts[src].add(tgt)

        elif nodes[src]["type"] == "concept" and nodes[tgt]["type"] == "course":
            course_concepts[tgt].add(src)

# -------------------------
# FALLBACK (STRICT)
# -------------------------
if len(course_concepts) < len(course_nodes):

    print("⚠️ Using semantic fallback (STRICT)")

    course_ids = list(course_nodes.keys())
    concept_ids = list(concept_nodes.keys())

    course_texts = [course_nodes[c]["text"] for c in course_ids]
    concept_texts = [concept_nodes[c]["label"] for c in concept_ids]

    course_emb = model.encode(course_texts)
    concept_emb = model.encode(concept_texts)

    sim_matrix = util.cos_sim(course_emb, concept_emb)

    for i, c_id in enumerate(course_ids):
        for j, con_id in enumerate(concept_ids):

            score = float(sim_matrix[i][j])

            if score > 0.65:  # 🔥 stricter threshold
                course_concepts[c_id].add(con_id)

course_embeddings = {}

for c, concept_ids in course_concepts.items():

    texts = list(set([
        concept_nodes[x]["label"]
        for x in concept_ids
        if x in concept_nodes
    ]))

    if len(texts) == 0:
        continue

    course_embeddings[c] = (texts, model.encode(texts))

course_semester = {}

for c_id, node in course_nodes.items():
    course_semester[c_id] = node["metadata"].get("semester", "Unknown")

rows = []

course_ids = list(course_embeddings.keys())

for c1, c2 in combinations(course_ids, 2):

    texts1, emb1 = course_embeddings[c1]
    texts2, emb2 = course_embeddings[c2]

    sim_matrix = util.cos_sim(emb1, emb2).cpu().numpy()

    sims = []
    match_details = []

    for i in range(len(texts1)):
        for j in range(len(texts2)):

            
            if texts1[i] == texts2[j]:
                continue

            score = float(sim_matrix[i][j])

            sims.append(score)

            match_details.append((
                texts1[i],
                texts2[j],
                score
            ))

    if len(sims) == 0:
        continue

    avg_sim = sum(sims) / len(sims)
    max_sim = max(sims)


    match_details.sort(key=lambda x: x[2], reverse=True)

    top_matches = match_details[:TOP_K_MATCHES]

    match_str = "; ".join([
        f"{a} ↔ {b} ({round(s,2)})"
        for a, b, s in top_matches
    ])

    rows.append([
        course_semester[c1],
        course_semester[c2],
        nodes[c1]["label"],
        nodes[c2]["label"],
        len(sims),
        round(avg_sim, 3),
        round(max_sim, 3),
        match_str
    ])
rows.sort(key=lambda x: x[5], reverse=True)


with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Semester 1",
        "Semester 2",
        "Course 1",
        "Course 2",
        "Concept Comparisons",
        "Avg Similarity",
        "Max Similarity",
        "Top Concept Matches"
    ])

    writer.writerows(rows)

print("Final report generated:", OUTPUT_FILE)