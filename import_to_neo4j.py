import json
from neo4j import GraphDatabase

NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "Aarav2006"

NODES_FILE = "/Users/aaravjhawar/Documents/Knowledge graph/nomic_semantic_export/nodes.jsonl"
EDGES_FILE = "/Users/aaravjhawar/Documents/Knowledge graph/nomic_semantic_export/semantic_edges.jsonl"

driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USER, NEO4J_PASSWORD)
)

def create_node(tx, node):
    label_map = {
        "course": "Course",
        "concept": "Concept",
        "learning_outcome": "LearningOutcome",
        "skill": "Skill"
    }

    node_label = label_map.get(node.get("type"), "Entity")
    metadata = node.get("metadata", {})

    tx.run(
        f"""
        MERGE (n:{node_label} {{id: $id}})
        SET n.label = $label,
            n.text = $text,
            n.semester = $semester
        """,
        id=node["id"],
        label=node.get("label", ""),
        text=node.get("text", ""),
        semester=metadata.get("semester")
    )

def create_edge(tx, edge):
    rel_type = edge["relation"].upper().replace(" ", "_")

    print("IMPORTING RELATION:", rel_type)

    tx.run(
        f"""
        MATCH (a {{id: $src}})
        MATCH (b {{id: $tgt}})
        MERGE (a)-[r:{rel_type}]->(b)
        SET r.similarity = $sim,
            r.confidence = $conf, 
            r.source_method = $method
        """,
        src=edge["source"],
        tgt=edge["target"],
        sim=edge.get("embedding_similarity", 0.0),
        conf=edge.get("label_confidence", 0.0),
        method=edge.get("source_method", "ontology_rules")
    )

with driver.session() as session:
    print("Creating ALL nodes...")
    with open(NODES_FILE, "r", encoding="utf-8") as f:
        for line in f:
            node = json.loads(line)
            session.execute_write(create_node, node)

    print("Creating semantic relationships...")
    with open(EDGES_FILE, "r", encoding="utf-8") as f:
        for line in f:
            edge = json.loads(line)
            session.execute_write(create_edge, edge)

driver.close()
print("Semantic graph import complete.")
