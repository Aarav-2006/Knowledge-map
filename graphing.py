from rdflib import Graph, Namespace, Literal, RDF, XSD, URIRef
from sentence_transformers import SentenceTransformer, util
import numpy as np

# Load TTL
g = Graph()
g.parse("courses.ttl", format="turtle")

schema = Namespace("http://schema.org/")
ex = Namespace("http://example.com/")
onto = Namespace("http://example.com/ontology/")

# Bind new namespace
g.bind("onto", onto)

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Extract skills
courses = {}
for s, p, o in g.triples((None, schema.skills, None)):
    if str(s).startswith("http://example.com/course/"):
        cid = str(s).split("/")[-1]
        courses.setdefault(cid, []).append(str(o))

# Embeddings
course_embeddings = {cid: model.encode(skills, convert_to_tensor=True)
                     for cid, skills in courses.items()}

# Similarity function
def course_similarity(c1, c2):
    sim_matrix = util.cos_sim(course_embeddings[c1], course_embeddings[c2]).cpu().numpy()
    return np.mean(sim_matrix)

# Add similarity triples
threshold = 0.70
course_ids = list(courses.keys())

for i in range(len(course_ids)):
    for j in range(i+1, len(course_ids)):
        c1, c2 = course_ids[i], course_ids[j]
        sim = course_similarity(c1, c2)
        if sim >= threshold:
            g.add((URIRef(f"http://example.com/course/{c1}"),
                   onto.similarTo,
                   URIRef(f"http://example.com/course/{c2}")))
            g.add((URIRef(f"http://example.com/course/{c1}"),
                   onto.similarityScore,
                   Literal(sim, datatype=XSD.float)))

# Save updated graph
g.serialize("courses_with_similarity.ttl", format="turtle")
print("Updated TTL with semantic similarity links saved.")
