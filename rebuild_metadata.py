import json
import sys
from pathlib import Path
from rdflib import RDF, XSD, BNode, Graph, Literal, Namespace, URIRef

# Namespaces
EX = Namespace("http://example.org/ontology/")
HF = Namespace("https://huggingface.co/")
DCTERMS = Namespace("http://purl.org/dc/terms/")

CHECKPOINT = Path("mradermacher_checkpoint.jsonl")
OUTPUT_TTL = Path("mradermacher_metadata.ttl")

def rebuild():
    g = Graph()
    g.bind("ex", EX); g.bind("hf", HF); g.bind("dcterms", DCTERMS)
    
    if not CHECKPOINT.exists():
        print(f"Error: {CHECKPOINT} not found in this folder.")
        return

    print(f"{'='*60}")
    print(f" REBUILDING RDF FROM CHECKPOINT: {CHECKPOINT}")
    print(f"{'='*60}")

    count = 0
    with open(CHECKPOINT, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                repo_id = rec.get("id", "unknown")
                model_uri = HF[repo_id]
                
                # Terminal Output: Progress update
                sys.stdout.write(f"\r[Processing] {repo_id[:50]:<55}")
                sys.stdout.flush()

                # Core Model Triples
                g.add((model_uri, RDF.type, EX.GGUFModel))
                g.add((model_uri, EX.repoId, Literal(repo_id)))
                
                # --- NEW LOGIC: Context Window & Meta ---
                if rec.get("context_window"):
                    g.add((model_uri, EX.contextWindow, Literal(rec["context_window"], datatype=XSD.integer)))
                
                if rec.get("architecture"):
                    g.add((model_uri, EX.architecture, Literal(rec["architecture"])))

                # --- NEW LOGIC: Variants & Estimated VRAM ---
                for qv in rec.get("quant_variants", []):
                    vnode = BNode()
                    g.add((model_uri, EX.hasVariant, vnode))
                    g.add((vnode, RDF.type, EX.QuantVariant))
                    g.add((vnode, EX.quantType, Literal(qv["quant_type"])))
                    
                    if qv.get("bit_depth"):
                        g.add((vnode, EX.bitDepth, Literal(qv["bit_depth"], datatype=XSD.float)))
                    
                    # Add the VRAM logic here
                    if qv.get("estimated_vram_gb"):
                        g.add((vnode, EX.estimatedVRAM_GB, Literal(qv["estimated_vram_gb"], datatype=XSD.float)))
                    
                    if qv.get("shard_count"):
                        g.add((vnode, EX.shardCount, Literal(qv["shard_count"], datatype=XSD.integer)))

                count += 1
            except Exception as e:
                print(f"\n[Error] Skipping line: {e}")
                continue 

    print(f"\n\n{'='*60}")
    print(f" SUCCESS: Processed {count} models.")
    print(f" Building Graph structure... ", end="", flush=True)
    
    # Final step: Save to file
    g.serialize(destination=str(OUTPUT_TTL), format="turtle")
    
    print(f"DONE.")
    print(f" Total Triples Generated: {len(g)}")
    print(f" Output File: {OUTPUT_TTL}")
    print(f"{'='*60}")

if __name__ == "__main__":
    rebuild()
