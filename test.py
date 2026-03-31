from rdflib import Graph, RDF, RDFS

g = Graph()
g.parse("ontology.ttl")

print("Classes in the ontology:")
for s in g.subjects(RDF.type, RDFS.Class):
    print(s)