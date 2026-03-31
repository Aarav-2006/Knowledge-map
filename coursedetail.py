from rdflib import Graph, Namespace, URIRef, Literal
from sentence_transformers import SentenceTransformer, util
import numpy as np
import pandas as pd
import networkx as nx

# Step 1: Load ontology
g = Graph()
g.parse("courses.ttl", format="turtle")

schema = Namespace("http://schema.org/")
onto_ns = Namespace("http://example.com/ontology/")

# Step 2: Load sentence transformer model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 3: Extract course data (skills, concepts, learning outcomes)
courses = {}
for s in g.subjects(None, None):
    if str(s).startswith("http://example.com/course/"):
        course_id = str(s).split("/")[-1]
        skills = [str(o) for o in g.objects(s, schema.skills)]
        concepts = [str(o) for o in g.objects(s, schema.concepts)]
        outcomes = [str(o) for o in g.objects(s, schema.learningOutcomes)]

        courses[course_id] = {
            "skills": skills,
            "concepts": concepts,
            "outcomes": outcomes
        }

# Step 4: Compute embeddings for all text attributes
for cid, data in courses.items():
    data["skill_emb"] = model.encode(data["skills"], convert_to_tensor=True) if data["skills"] else None
    data["concept_emb"] = model.encode(data["concepts"], convert_to_tensor=True) if data["concepts"] else None
    data["outcome_emb"] = model.encode(data["outcomes"], convert_to_tensor=True) if data["outcomes"] else None

# Step 5: Cross-course similarity (skills only)
def detailed_course_similarity(course_a, course_b):
    skills_a, emb_a = courses[course_a]["skills"], courses[course_a]["skill_emb"]
    skills_b, emb_b = courses[course_b]["skills"], courses[course_b]["skill_emb"]

    if emb_a is None or emb_b is None:
        return 0, []

    sim_matrix = util.cos_sim(emb_a, emb_b).cpu().numpy()
    matches = []

    for i, skill_a in enumerate(skills_a):
        for j, skill_b in enumerate(skills_b):
            matches.append({
                "Course A": course_a,
                "Course B": course_b,
                "Skill A": skill_a,
                "Skill B": skill_b,
                "Skill Similarity": sim_matrix[i, j]
            })

    return np.mean(sim_matrix), matches

# Step 6: Compute all pairwise course similarities
summary_data, all_matches = [], []
course_ids = list(courses.keys())

for i in range(len(course_ids)):
    for j in range(i + 1, len(course_ids)):
        c1, c2 = course_ids[i], course_ids[j]
        avg_sim, matches = detailed_course_similarity(c1, c2)
        summary_data.append({
            "Course A": c1,
            "Course B": c2,
            "Average Skill Similarity": avg_sim
        })
        all_matches.extend(matches)

# Step 7: Intra-course relationships (Skill→Concept, Concept→Outcome)
relationships = []
for cid, data in courses.items():
    if data["skills"] and data["concepts"]:
        sim_sc = util.cos_sim(data["skill_emb"], data["concept_emb"]).cpu().numpy()
        for i, s in enumerate(data["skills"]):
            for j, c in enumerate(data["concepts"]):
                relationships.append({
                    "Course": cid, "Source Type": "Skill", "Source": s,
                    "Target Type": "Concept", "Target": c, "Similarity": sim_sc[i, j]
                })

    if data["concepts"] and data["outcomes"]:
        sim_co = util.cos_sim(data["concept_emb"], data["outcome_emb"]).cpu().numpy()
        for i, c in enumerate(data["concepts"]):
            for j, o in enumerate(data["outcomes"]):
                relationships.append({
                    "Course": cid, "Source Type": "Concept", "Source": c,
                    "Target Type": "Outcome", "Target": o, "Similarity": sim_co[i, j]
                })
                                                                             
# Step 8: Save results to Excel
df_summary = pd.DataFrame(summary_data).sort_values(by="Average Skill Similarity", ascending=False)
df_matches = pd.DataFrame(all_matches)
df_rel = pd.DataFrame(relationships)

output_file = "course_skill_similarity.xlsx"
with pd.ExcelWriter(output_file) as writer:
    df_summary.to_excel(writer, sheet_name="Course Similarity Summary", index=False)
    df_matches.to_excel(writer, sheet_name="Detailed Skill Matches", index=False)
    df_rel.to_excel(writer, sheet_name="Intra-course Relationships", index=False)

print(f"✅ Excel results saved to '{output_file}'")

# Step 9: Create RDF relationships for ontology map
for rel in relationships:
    s = URIRef(f"http://example.com/course/{rel['Course']}/{rel['Source'].replace(' ', '_')}")
    o = URIRef(f"http://example.com/course/{rel['Course']}/{rel['Target'].replace(' ', '_')}")
    g.add((s, onto_ns.relatedTo, o))
    g.add((s, onto_ns.similarityScore, Literal(rel["Similarity"])))

g.serialize("course_ontology_map.ttl", format="turtle")
print("✅ Ontological map saved as 'course_ontology_map.ttl'")

# Step 10: Export to GEXF for visualization
G = nx.Graph()
for rel in relationships:
    G.add_edge(rel["Source"], rel["Target"], weight=rel["Similarity"], course=rel["Course"])

nx.write_gexf(G, "ontology_network.gexf")
print("✅ Graph visualization saved as 'ontology_network.gexf'")

print("\n🎯 Ontological Knowledge Map Generation Complete!")
