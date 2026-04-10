import rdflib

g = rdflib.Graph()
g.parse("/home/ssime/HFscrape/mradermacher_metadata.ttl", format="turtle")
g.serialize("/home/ssime/HFscrape/mradermacher_metadata.nt", format="nt")
print("Conversion complete")
