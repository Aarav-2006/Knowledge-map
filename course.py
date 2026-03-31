from rdflib import Graph, Namespace
from sentence_transformers import SentenceTransformer, util
import numpy as np
import pandas as pd

# Load the ontology
g = Graph()
g.parse("courses.ttl", format="turtle")

schema = Namespace("http://schema.org/")

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 1: Extract skills for each course
courses = {}
for s, p, o in g.triples((None, schema.skills, None)):
    if str(s).startswith("http://example.com/course/"):
        course_id = str(s).split("/")[-1]
        if course_id not in courses:
            courses[course_id] = []
        courses[course_id].append(str(o))

# Step 2: Compute embeddings for each skill
course_embeddings = {}
for course_id, skills in courses.items():
    embeddings = model.encode(skills, convert_to_tensor=True)
    course_embeddings[course_id] = (skills, embeddings)

# Step 3: Compare courses skill-by-skill
def detailed_course_similarity(course_a, course_b):
    skills_a, emb_a = course_embeddings[course_a]
    skills_b, emb_b = course_embeddings[course_b]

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

    avg_sim = np.mean(sim_matrix)
    return avg_sim, matches

# Step 4: Compare all pairs of courses and collect data
all_matches = []
summary_data = []
course_ids = list(courses.keys())

for i in range(len(course_ids)):
    for j in range(i + 1, len(course_ids)):
        c1, c2 = course_ids[i], course_ids[j]
        avg_sim, matches = detailed_course_similarity(c1, c2)
        all_matches.extend(matches)
        summary_data.append({
            "Course A": c1,
            "Course B": c2,
            "Average Skill Similarity": avg_sim
        })

# Step 5: Convert to DataFrames
df_matches = pd.DataFrame(all_matches)
df_summary = pd.DataFrame(summary_data).sort_values(by="Average Skill Similarity", ascending=False)

# Step 6: Save to Excel file
output_file = "course_skill_similarity.xlsx"
with pd.ExcelWriter(output_file) as writer:
    df_summary.to_excel(writer, sheet_name="Course Similarity Summary", index=False)
    df_matches.to_excel(writer, sheet_name="Detailed Skill Matches", index=False)

print(f"✅ Results saved successfully to '{output_file}'")
