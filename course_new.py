import json
import re
import time
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sentence_transformers import util as st_util
import torch

# CONFIG
inputpath = Path("/Users/aaravjhawar/Downloads/courses_flattened.json")
out_dir = Path("nomic_semantic_export")
out_dir.mkdir(exist_ok=True)

embeddingmodel = "all-MiniLM-L6-v2"
threshold = 0.62
top_k = 12

SAVE_EMBEDDINGS = False
EMBEDDINGS_FILE = out_dir / "embeddings.npy"


# HELPERS
def safe_id(prefix: str, s: str) -> str:
    s = str(s or "")
    normalized = "".join(c if c.isalnum() else "_" for c in s.strip().lower())
    return f"{prefix}::{normalized}" if normalized else f"{prefix}::unknown_{int(time.time()*1000)%10000}"

def add_node_if_missing(
    nodes: Dict[str, dict],
    entries_for_embedding: List[Tuple[str, str]],
    node_id: str,
    ntype: str,
    label: str,
    text: str,
    metadata: dict = None
):
    if node_id not in nodes:
        nodes[node_id] = {
            "id": node_id,
            "type": ntype,
            "label": label,
            "text": text,
            "metadata": metadata or {}
        }
        entries_for_embedding.append((node_id, text))


# ONTOLOGY-DRIVEN RELATION INFERENCE

def infer_relation(src_node, tgt_node, similarity):
    src_type = src_node["type"]
    tgt_type = tgt_node["type"]

    if similarity < threshold:
        return None

    if src_type == "course" and tgt_type == "concept":
        return "TEACHES"

    if src_type == "course" and tgt_type == "learning_outcome":
        return "HAS_OUTCOME"

    if src_type == "course" and tgt_type == "course":
        return "REQUIRES"

    if src_type == "learning_outcome" and tgt_type == "concept":
        return "DEPENDS_ON"

    if src_type == "concept" and tgt_type == "concept":
        return None


    return None


# LOAD DATA
if not inputpath.exists():
    raise FileNotFoundError(f"Input file not found at {inputpath}")

with inputpath.open("r", encoding="utf-8") as f:
    rows = json.load(f)

nodes = {}
entries_for_embedding = []

# BUILD NODES

for rec in rows:
    course_code = rec.get("course_code") or rec.get("course") or ""
    course_name = rec.get("course") or ""
    concept = rec.get("concept")
    outcome = rec.get("learning_outcome")
    skill = rec.get("skill")
    semester = rec.get("semester")
    prereq = rec.get("prereq")

    course_id = safe_id("course", course_code or course_name)
    course_text = (
        f"{course_code} — {course_name}. "
        f"Semester: {semester or 'unknown'}. "
        f"Skills: {skill or ''}. "
        f"Outcomes: {outcome or ''}."
    )

    add_node_if_missing(
        nodes,
        entries_for_embedding,
        course_id,
        "course",
        course_code or course_name,
        course_text,
        {"course_code": course_code, "course_name": course_name, "semester": semester}
    )

    if concept:
        concept_id = safe_id("concept", concept)
        concept_text = f"Concept: {concept}. Skills: {skill or ''}. Outcomes: {outcome or ''}."
        add_node_if_missing(
            nodes,
            entries_for_embedding,
            concept_id,
            "concept",
            concept,
            concept_text,
            {"learning_outcome": outcome, "skill": skill}
        )

    if outcome:
        lo_id = safe_id("learning_outcome", outcome)
        lo_text = f"Learning outcome: {outcome}. Covered in {course_code or course_name}."
        add_node_if_missing(
            nodes,
            entries_for_embedding,
            lo_id,
            "learning_outcome",
            outcome,
            lo_text,
            {"course": course_code or course_name}
        )

    if prereq:
        if re.match(r"^[A-Z]{1,4}\d{2,4}$", str(prereq).strip()):
            p_id = safe_id("course", prereq)
            p_text = f"Course prerequisite: {prereq}."
            add_node_if_missing(nodes, entries_for_embedding, p_id, "course", prereq, p_text)
        else:
            p_id = safe_id("concept", prereq)
            p_text = f"Prerequisite concept: {prereq}."
            add_node_if_missing(nodes, entries_for_embedding, p_id, "concept", prereq, p_text)

print(f"Built {len(nodes)} nodes; embedding {len(entries_for_embedding)} texts.")


# EMBEDDINGS
embed_model = SentenceTransformer(embeddingmodel)

ids = [t[0] for t in entries_for_embedding]
texts = [t[1] for t in entries_for_embedding]

embs = embed_model.encode(texts, convert_to_tensor=True, show_progress_bar=True)

# CANDIDATE EDGE GENERATION
cand_edges = []

print("Finding candidate neighbors...")
for i, src_id in enumerate(tqdm(ids, desc="neighbors")):
    sims = st_util.cos_sim(embs[i], embs)[0].cpu().numpy()
    ranked = np.argsort(-sims)
    found = 0

    for j in ranked:
        if j == i or found >= top_k:
            continue

        score = float(sims[j])
        if score < threshold:
            continue

        cand_edges.append({
            "source": src_id,
            "target": ids[j],
            "sim": score
        })
        found += 1

# Deduplicate
edge_map = {}
for e in cand_edges:
    key = (e["source"], e["target"])
    if key not in edge_map or e["sim"] > edge_map[key]["sim"]:
        edge_map[key] = e

candidates = list(edge_map.values())
print(f"Candidate semantic edges: {len(candidates)}")

# ONTOLOGY-BASED LABELING
semantic_edges = []

print("Applying ontology-driven relationship labeling...")
for e in tqdm(candidates, desc="labeling"):
    src = nodes[e["source"]]
    tgt = nodes[e["target"]]

    relation = infer_relation(src, tgt, e["sim"])
    if relation is None:
        continue

    semantic_edges.append({
        "source": e["source"],
        "target": e["target"],
        "relation": relation,
        "embedding_similarity": e["sim"],
        "label_confidence": e["sim"],
        "source_method": "ontology_rules"
    })

print(f"Semantic edges kept: {len(semantic_edges)}")


nodes_out = out_dir / "nodes.jsonl"
edges_out = out_dir / "semantic_edges.jsonl"

with open(nodes_out, "w", encoding="utf-8") as f:
    for n in nodes.values():
        f.write(json.dumps(n, ensure_ascii=False) + "\n")

with open(edges_out, "w", encoding="utf-8") as f:
    for e in semantic_edges:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")

print(f"Wrote {len(nodes)} nodes → {nodes_out}")
print(f"Wrote {len(semantic_edges)} semantic edges → {edges_out}")
