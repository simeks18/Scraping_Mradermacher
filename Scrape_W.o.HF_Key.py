"""
mradermacher_deep_scraper.py  (v2 – concurrent + safe)
============================================================
Full-pipeline deep extraction for the mradermacher Hugging Face
repository.  Produces:
  • mradermacher_metadata.ttl    – RDF Turtle knowledge graph
  • mradermacher_metadata.json   – flat JSON record list
  • mradermacher_sparql.rq       – ready-to-run SPARQL query library
  • mradermacher_checkpoint.jsonl – crash-safe resume file

Speed strategy (block-safe)
---------------------------
  • ThreadPoolExecutor – N workers process models concurrently
  • Per-worker token-bucket rate limiter – stays well under HF limits
  • Shared base-model config cache – one fetch per unique base model,
    not one per quantization repo that shares the same base
  • Explicit per-call timeouts on every network operation
  • Exponential backoff on 429 / 5xx (never hammers on rate limit)
  • Checkpoint written atomically after each model – resume any time

Safe defaults
-------------
  WORKERS  = 8    comfortable for HF anonymous rate limit (~300 req/min)
  TIMEOUT  = 25s  hard ceiling per network call (kills hangs like model 7051)
  Set HF_TOKEN env-var for authenticated requests (higher limit ~1000 req/min,
  lets you safely raise WORKERS to 16-20).
"""

import json
import os
import re
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError
from rdflib import RDF, XSD, BNode, Graph, Literal, Namespace, URIRef

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  ← edit these
# ─────────────────────────────────────────────────────────────────────────────

AUTHOR        = "mradermacher"
OUTPUT_TTL    = Path("mradermacher_metadata.ttl")
OUTPUT_JSON   = Path("mradermacher_metadata.json")
OUTPUT_SPARQL = Path("mradermacher_sparql.rq")
CHECKPOINT    = Path("mradermacher_checkpoint.jsonl")

MAX_MODELS: Optional[int] = None   # None = full run

# Concurrency & rate control
WORKERS          = 10      # parallel threads  (raise to 16 with HF_TOKEN)
REQUESTS_PER_MIN = 300    # stay under HF anon limit of ~300/min
TIMEOUT          = 25     # seconds per network call before hard-kill
RETRY_LIMIT      = 3
RETRY_BASE_DELAY = 2.0    # seconds (doubles on each retry)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL SETUP
# ─────────────────────────────────────────────────────────────────────────────

socket.setdefaulttimeout(TIMEOUT)

HF_TOKEN = os.environ.get("")
api = HfApi(token="")


# ─────────────────────────────────────────────────────────────────────────────
# NAMESPACES
# ─────────────────────────────────────────────────────────────────────────────

EX      = Namespace("http://example.org/ontology/")
HF      = Namespace("https://huggingface.co/")
MLS     = Namespace("http://www.w3.org/ns/mls#")
DCTERMS = Namespace("http://purl.org/dc/terms/")

# ─────────────────────────────────────────────────────────────────────────────
# TOKEN-BUCKET RATE LIMITER  (shared across all threads)
# ─────────────────────────────────────────────────────────────────────────────

class RateLimiter:
    """
    Thread-safe token bucket.
    All workers share one instance so the aggregate rate stays bounded
    regardless of how many threads are running.
    """
    def __init__(self, calls_per_minute: int):
        self._interval = 60.0 / calls_per_minute
        self._lock     = threading.Lock()
        self._next_ok  = time.monotonic()

    def acquire(self) -> None:
        with self._lock:
            now  = time.monotonic()
            wait = self._next_ok - now
            if wait > 0:
                time.sleep(wait)
            self._next_ok = time.monotonic() + self._interval

limiter = RateLimiter(REQUESTS_PER_MIN)

# ─────────────────────────────────────────────────────────────────────────────
# SHARED BASE-MODEL CONFIG CACHE
# ─────────────────────────────────────────────────────────────────────────────
# Many GGUF repos share the same base model (e.g. thousands of repos all
# point to meta-llama/Meta-Llama-3-8B). Without a cache every one of those
# would separately fetch the same config.json. With a cache it's one fetch.

_config_cache: Dict[str, Optional[Dict]] = {}
_cache_lock   = threading.Lock()

# ─────────────────────────────────────────────────────────────────────────────
# CHECKPOINT  (thread-safe line-append)
# ─────────────────────────────────────────────────────────────────────────────

_ckpt_lock = threading.Lock()

def load_checkpoint() -> Tuple[Dict[str, bool], List[Dict]]:
    seen: Dict[str, bool] = {}
    records: List[Dict]   = []
    if not CHECKPOINT.exists():
        return seen, records
    with CHECKPOINT.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                seen[rec["id"]] = True
                records.append(rec)
            except json.JSONDecodeError:
                pass   # partial line from prior crash — skip it
    print(f"  Resuming: {len(records)} records already saved.")
    return seen, records


def save_checkpoint(rec: Dict) -> None:
    with _ckpt_lock:
        with CHECKPOINT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")

# ─────────────────────────────────────────────────────────────────────────────
# QUANTIZATION BIT-DEPTH LOOKUP
# ─────────────────────────────────────────────────────────────────────────────

QUANT_BITS: Dict[str, float] = {
    "Q2_K": 2.5,  "Q3_K_S": 3.0,  "Q3_K_M": 3.35, "Q3_K_L": 3.6,
    "Q4_0": 4.0,  "Q4_1":   4.5,  "Q4_K_S": 4.0,  "Q4_K_M": 4.5,
    "Q5_0": 5.0,  "Q5_1":   5.5,  "Q5_K_S": 5.0,  "Q5_K_M": 5.5,
    "Q6_K": 6.0,  "Q8_0":   8.0,
    "IQ1_S":   1.5, "IQ2_XXS": 2.0, "IQ2_XS": 2.3, "IQ2_S": 2.5,
    "IQ3_XXS": 3.0, "IQ3_XS":  3.3, "IQ3_S":  3.5, "IQ3_M": 3.7,
    "IQ4_XS":  4.0, "IQ4_NL":  4.5,
    "F16": 16.0, "BF16": 16.0, "F32": 32.0,
}

# ─────────────────────────────────────────────────────────────────────────────
# NETWORK HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _call_with_retry(fn, *args, label: str = "", **kwargs):
    """
    Call fn(*args) through the rate limiter with exponential backoff.
    - 404 / private repo  → return None immediately (don't retry)
    - 429 rate limit      → wait 3x longer before retry
    - 5xx / timeout       → standard exponential backoff
    """
    delay = RETRY_BASE_DELAY
    for attempt in range(RETRY_LIMIT):
        try:
            limiter.acquire()
            return fn(*args, **kwargs)
        except RepositoryNotFoundError:
            return None    # private or deleted – permanent, don't retry
        except EntryNotFoundError:
            return None    # file doesn't exist – permanent
        except Exception as exc:
            msg = str(exc).lower()
            is_rate   = "429" in msg or "rate limit" in msg
            is_server = any(c in msg for c in ("500","502","503","504"))
            is_time   = "timeout" in msg or "timed out" in msg

            if attempt < RETRY_LIMIT - 1 and (is_rate or is_server or is_time):
                wait = delay * (3 if is_rate else 1)
                print(f"    ⚠  [{label}] retry {attempt+1} in {wait:.0f}s: {exc}")
                time.sleep(wait)
                delay *= 2
            else:
                print(f"    ✗  [{label}] gave up: {exc}")
                return None
    return None


def fetch_json_file(repo_id: str, filename: str) -> Optional[Dict]:
    def _inner():
        path = hf_hub_download(
            repo_id=repo_id, filename=filename,
            repo_type="model", token=HF_TOKEN
        )
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return _call_with_retry(_inner, label=f"{repo_id}/{filename}")


def fetch_readme(repo_id: str) -> str:
    def _inner():
        path = hf_hub_download(
            repo_id=repo_id, filename="README.md",
            repo_type="model", token=HF_TOKEN
        )
        return Path(path).read_text(encoding="utf-8", errors="ignore")
    result = _call_with_retry(_inner, label=f"{repo_id}/README.md")
    return result or ""


def list_files_safe(repo_id: str) -> List[str]:
    def _inner():
        return list(api.list_repo_files(repo_id=repo_id, token=HF_TOKEN))
    result = _call_with_retry(_inner, label=f"files({repo_id})")
    return result or []


def fetch_config_cached(repo_id: str) -> Optional[Dict]:
    """Fetch config.json with shared cross-thread cache."""
    with _cache_lock:
        if repo_id in _config_cache:
            return _config_cache[repo_id]
    # fetch outside the lock so we don't block other threads
    cfg = fetch_json_file(repo_id, "config.json")
    with _cache_lock:
        _config_cache[repo_id] = cfg
    return cfg


def get_config_with_base_follow(
    repo_id: str, card_data
) -> Tuple[Optional[Dict], str]:
    cfg = fetch_config_cached(repo_id)
    if cfg:
        return cfg, repo_id

    base = None
    if card_data:
        base = getattr(card_data, "base_model", None)
        if isinstance(base, list):
            base = base[0] if base else None
        if base:
            base = str(base).strip()

    if base:
        cfg = fetch_config_cached(base)
        if cfg:
            return cfg, base

    return None, repo_id

# ─────────────────────────────────────────────────────────────────────────────
# PURE COMPUTATION  (no I/O, no locks — safe to call from any thread)
# ─────────────────────────────────────────────────────────────────────────────

def estimate_params(config: Dict) -> Optional[int]:
    try:
        h   = config.get("hidden_size", 0)
        ffn = config.get("intermediate_size", 0) or config.get("ffn_dim", 0)
        n   = config.get("num_hidden_layers", 0)
        v   = config.get("vocab_size", 0)
        if not (h and n and v):
            return None
        return int(v * h * 2 + n * ((4 * h * h) + (2 * h * ffn if ffn else 0)))
    except Exception:
        return None


def estimate_vram_gb(
    params: int, bpw: float,
    context: int = 4096, hidden: int = 4096
) -> float:
    model_gb = (params * bpw) / 8 / 1e9
    kv_gb    = (2 * context * hidden * 2 * 2) / 1e9
    return round(model_gb + kv_gb, 2)


def detect_quantizations(files: List[str]) -> List[Dict]:
    shard_map: Dict[str, List[str]] = {}
    for f in files:
        if not f.endswith(".gguf"):
            continue
        stem = re.sub(r"-\d{5}-of-\d{5}$", "", Path(f).stem)
        shard_map.setdefault(stem, []).append(f)

    results = []
    for stem, parts in shard_map.items():
        quant_type = "UNKNOWN"
        for key in sorted(QUANT_BITS.keys(), key=len, reverse=True):
            if key.upper() in stem.upper():
                quant_type = key
                break
        results.append({
            "quant_type":  quant_type,
            "bit_depth":   QUANT_BITS.get(quant_type),
            "sharded":     len(parts) > 1,
            "shard_count": len(parts),
            "files":       parts,
        })
    return results


def extract_imatrix_info(files: List[str], readme: str) -> Dict:
    imatrix_files = [f for f in files if "imatrix" in f.lower()]
    dataset_name  = None
    if imatrix_files and readme:
        for pat in [
            r"calibration[_ ]?data[:\s]+([^\n,]+)",
            r"imatrix[_ ]?data[:\s]+([^\n,]+)",
            r"dataset[:\s]+([^\n,]+)",
            r"(wikitext|fineweb|pile|c4)",
        ]:
            m = re.search(pat, readme, re.IGNORECASE)
            if m:
                dataset_name = (m.group(1) if m.lastindex else m.group(0)).strip()[:80]
                break
    return {
        "has_imatrix":     bool(imatrix_files),
        "imatrix_files":   imatrix_files,
        "imatrix_dataset": dataset_name,
    }

# ─────────────────────────────────────────────────────────────────────────────
# PER-MODEL WORKER  (runs concurrently in thread pool)
# ─────────────────────────────────────────────────────────────────────────────

def process_model(m) -> Optional[Dict]:
    repo_id = m.id

    rec: Dict[str, Any] = {
        "id":            repo_id,
        "url":           f"https://huggingface.co/{repo_id}",
        "last_modified": str(m.last_modified) if m.last_modified else None,
        "downloads":     m.downloads,
        "likes":         getattr(m, "likes", None),
        "tags":          list(m.tags or []),
        "base_model":    None,
    }

    card = m.card_data
    if card:
        base = getattr(card, "base_model", None)
        if isinstance(base, list):
            base = base[0] if base else None
        rec["base_model"] = str(base).strip() if base else None

    cfg, cfg_src = get_config_with_base_follow(repo_id, card)
    rec["config_source_repo"] = cfg_src if cfg_src != repo_id else None

    if cfg:
        arch_list = cfg.get("architectures", [])
        rec["architecture"]        = arch_list[0] if arch_list else cfg.get("model_type")
        rec["context_window"]      = cfg.get("max_position_embeddings")
        rec["hidden_size"]         = cfg.get("hidden_size")
        rec["intermediate_size"]   = cfg.get("intermediate_size") or cfg.get("ffn_dim")
        rec["num_hidden_layers"]   = cfg.get("num_hidden_layers")
        rec["num_attention_heads"] = cfg.get("num_attention_heads")
        rec["num_key_value_heads"] = cfg.get("num_key_value_heads")
        rec["vocab_size"]          = cfg.get("vocab_size")
        nah = cfg.get("num_attention_heads", 0)
        nkv = cfg.get("num_key_value_heads", 0)
        rec["uses_gqa"]            = bool(nkv and nah and nkv < nah)
        rec["estimated_params"]    = estimate_params(cfg)
    else:
        for k in ["architecture","context_window","hidden_size","intermediate_size",
                  "num_hidden_layers","num_attention_heads","num_key_value_heads",
                  "vocab_size","uses_gqa","estimated_params"]:
            rec[k] = None

    files = list_files_safe(repo_id)
    rec["total_file_count"] = len(files)
    rec["quant_variants"]   = detect_quantizations(files)

    for qv in rec["quant_variants"]:
        if qv.get("bit_depth") and rec.get("estimated_params"):
            qv["estimated_vram_gb"] = estimate_vram_gb(
                rec["estimated_params"], qv["bit_depth"],
                context=rec.get("context_window") or 4096,
                hidden =rec.get("hidden_size")    or 4096,
            )

    readme = fetch_readme(repo_id)
    rec.update(extract_imatrix_info(files, readme))

    return rec

# ─────────────────────────────────────────────────────────────────────────────
# MAIN SCRAPE LOOP
# ─────────────────────────────────────────────────────────────────────────────

def scrape() -> List[Dict]:
    print(f"\n{'='*64}")
    print(f"  mradermacher Deep Scraper  v2  (concurrent)")
    print(f"  Workers : {WORKERS}  |  Rate: {REQUESTS_PER_MIN} req/min  |  Timeout: {TIMEOUT}s")
    print(f"  Token   : {'yes — higher limits' if HF_TOKEN else 'no  (export HF_TOKEN to speed up)'}")
    print(f"{'='*64}\n")

    seen, records = load_checkpoint()

    print("Fetching model listing… ", end="", flush=True)
    all_models = list(api.list_models(author=AUTHOR, cardData=True, full=True))
    print(f"{len(all_models)} found.")

    todo = [m for m in all_models if m.id not in seen]
    if MAX_MODELS:
        todo = todo[:MAX_MODELS]

    print(f"  {len(seen)} already done  |  {len(todo)} to process\n")

    done_count = len(seen)
    total      = len(seen) + len(todo)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(process_model, m): m.id for m in todo}

        for future in as_completed(futures):
            repo_id = futures[future]
            done_count += 1
            try:
                rec = future.result()
                if rec:
                    save_checkpoint(rec)
                    records.append(rec)
                    arch = rec.get("architecture") or "?"
                    cached = len(_config_cache)
                    print(f"  [{done_count:>5}/{total}] ✓  {repo_id}  ({arch})  cache={cached}")
                else:
                    print(f"  [{done_count:>5}/{total}] ✗  {repo_id}  (no data)")
            except Exception as exc:
                print(f"  [{done_count:>5}/{total}] ✗  {repo_id}  ERROR: {exc}")

    print(f"\n✓ Complete — {len(records)} total records\n")
    return records

# ─────────────────────────────────────────────────────────────────────────────
# RDF GRAPH BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_graph(records: List[Dict]) -> Graph:
    g = Graph()
    g.bind("ex", EX); g.bind("hf", HF); g.bind("mls", MLS); g.bind("dcterms", DCTERMS)

    for rec in records:
        model = HF[rec["id"]]
        g.add((model, RDF.type,         EX.GGUFModel))
        g.add((model, EX.repoId,        Literal(rec["id"])))
        g.add((model, EX.url,           URIRef(rec["url"])))
        g.add((model, DCTERMS.modified, Literal(str(rec.get("last_modified","")), datatype=XSD.string)))

        for prop, val, dt in [
            ("downloads",         rec.get("downloads"),           XSD.integer),
            ("likes",             rec.get("likes"),               XSD.integer),
            ("contextWindow",     rec.get("context_window"),      XSD.integer),
            ("hiddenSize",        rec.get("hidden_size"),         XSD.integer),
            ("intermediateSize",  rec.get("intermediate_size"),   XSD.integer),
            ("numHiddenLayers",   rec.get("num_hidden_layers"),   XSD.integer),
            ("numAttentionHeads", rec.get("num_attention_heads"), XSD.integer),
            ("numKVHeads",        rec.get("num_key_value_heads"), XSD.integer),
            ("vocabSize",         rec.get("vocab_size"),          XSD.integer),
            ("estimatedParams",   rec.get("estimated_params"),    XSD.long),
        ]:
            if val is not None:
                g.add((model, EX[prop], Literal(val, datatype=dt)))

        if rec.get("architecture"):
            g.add((model, EX.architecture, Literal(rec["architecture"])))
        if rec.get("uses_gqa") is not None:
            g.add((model, EX.usesGQA, Literal(rec["uses_gqa"], datatype=XSD.boolean)))
        if rec.get("base_model"):
            g.add((model, EX.isQuantizationOf, HF[str(rec["base_model"])]))
        g.add((model, EX.hasImatrix, Literal(rec.get("has_imatrix", False), datatype=XSD.boolean)))
        if rec.get("imatrix_dataset"):
            g.add((model, EX.imatrixDataset, Literal(rec["imatrix_dataset"])))
        for tag in rec.get("tags", []):
            g.add((model, EX.tag, Literal(tag)))

        for qv in rec.get("quant_variants", []):
            vnode = BNode()
            g.add((model, EX.hasVariant, vnode))
            g.add((vnode, RDF.type,       EX.QuantVariant))
            g.add((vnode, EX.quantType,   Literal(qv["quant_type"])))
            if qv.get("bit_depth") is not None:
                g.add((vnode, EX.bitDepth,   Literal(qv["bit_depth"],   datatype=XSD.float)))
            g.add((vnode, EX.sharded,     Literal(qv["sharded"],     datatype=XSD.boolean)))
            g.add((vnode, EX.shardCount,  Literal(qv["shard_count"], datatype=XSD.integer)))
            if qv.get("estimated_vram_gb") is not None:
                g.add((vnode, EX.estimatedVRAM_GB, Literal(qv["estimated_vram_gb"], datatype=XSD.float)))
            for f in qv["files"]:
                g.add((vnode, EX.filePath, Literal(f)))

    return g

# ─────────────────────────────────────────────────────────────────────────────
# SPARQL QUERY LIBRARY
# ─────────────────────────────────────────────────────────────────────────────

SPARQL_QUERIES = '''
# =============================================================================
#  mradermacher SPARQL Query Library
#  Load mradermacher_metadata.ttl into Apache Jena Fuseki and run these.
# =============================================================================

PREFIX ex:      <http://example.org/ontology/>
PREFIX hf:      <https://huggingface.co/>
PREFIX xsd:     <http://www.w3.org/2001/XMLSchema#>
PREFIX dcterms: <http://purl.org/dc/terms/>

# Q01  All unique architectures with counts
SELECT ?arch (COUNT(?model) AS ?count)
WHERE { ?model ex:architecture ?arch . }
GROUP BY ?arch ORDER BY DESC(?count)

# Q02  Full metadata dump ordered by downloads
SELECT ?model ?repoId ?arch ?contextWindow ?estimatedParams
       ?usesGQA ?vocabSize ?numLayers ?downloads ?likes
WHERE {
  ?model a ex:GGUFModel .
  OPTIONAL { ?model ex:repoId          ?repoId }
  OPTIONAL { ?model ex:architecture    ?arch }
  OPTIONAL { ?model ex:contextWindow   ?contextWindow }
  OPTIONAL { ?model ex:estimatedParams ?estimatedParams }
  OPTIONAL { ?model ex:usesGQA         ?usesGQA }
  OPTIONAL { ?model ex:vocabSize       ?vocabSize }
  OPTIONAL { ?model ex:numHiddenLayers ?numLayers }
  OPTIONAL { ?model ex:downloads       ?downloads }
  OPTIONAL { ?model ex:likes           ?likes }
} ORDER BY DESC(?downloads)

# Q03  Context window above threshold (edit value)
SELECT ?model ?repoId ?arch ?contextWindow
WHERE {
  ?model ex:contextWindow ?contextWindow ; ex:repoId ?repoId .
  OPTIONAL { ?model ex:architecture ?arch }
  FILTER (?contextWindow >= 32768)
} ORDER BY DESC(?contextWindow)

# Q04  All GQA models
SELECT ?model ?repoId ?arch ?numAttHeads ?numKVHeads
WHERE {
  ?model ex:usesGQA "true"^^xsd:boolean ; ex:repoId ?repoId .
  OPTIONAL { ?model ex:architecture      ?arch }
  OPTIONAL { ?model ex:numAttentionHeads ?numAttHeads }
  OPTIONAL { ?model ex:numKVHeads        ?numKVHeads }
}

# Q05  Models with imatrix files
SELECT ?model ?repoId ?imatrixDataset
WHERE {
  ?model ex:hasImatrix "true"^^xsd:boolean ; ex:repoId ?repoId .
  OPTIONAL { ?model ex:imatrixDataset ?imatrixDataset }
} ORDER BY ?repoId

# Q06  VRAM budget filter (edit limit)
SELECT ?model ?repoId ?arch ?quantType ?bitDepth ?estimatedVRAM
WHERE {
  ?model a ex:GGUFModel ; ex:repoId ?repoId ; ex:hasVariant ?v .
  ?v ex:estimatedVRAM_GB ?estimatedVRAM ; ex:quantType ?quantType ; ex:bitDepth ?bitDepth .
  OPTIONAL { ?model ex:architecture ?arch }
  FILTER (?estimatedVRAM <= 12.0)
} ORDER BY ?estimatedVRAM

# Q07  Quant types with bit depths and counts
SELECT DISTINCT ?quantType ?bitDepth (COUNT(?v) AS ?count)
WHERE {
  ?model ex:hasVariant ?v .
  ?v ex:quantType ?quantType .
  OPTIONAL { ?v ex:bitDepth ?bitDepth }
} GROUP BY ?quantType ?bitDepth ORDER BY ?bitDepth

# Q08  Sharded models
SELECT ?model ?repoId ?quantType ?shardCount
WHERE {
  ?model ex:repoId ?repoId ; ex:hasVariant ?v .
  ?v ex:sharded "true"^^xsd:boolean ; ex:quantType ?quantType ; ex:shardCount ?shardCount .
} ORDER BY DESC(?shardCount)

# Q09  Top 20 by downloads
SELECT ?repoId ?arch ?downloads ?likes
WHERE {
  ?model ex:repoId ?repoId ; ex:downloads ?downloads .
  OPTIONAL { ?model ex:architecture ?arch }
  OPTIONAL { ?model ex:likes        ?likes }
} ORDER BY DESC(?downloads) LIMIT 20

# Q10  Architecture x context window matrix
SELECT ?arch (MIN(?ctx) AS ?minCtx)(MAX(?ctx) AS ?maxCtx)(COUNT(?m) AS ?count)
WHERE { ?m ex:architecture ?arch ; ex:contextWindow ?ctx . }
GROUP BY ?arch ORDER BY DESC(?count)

# Q11  Parameter range filter (edit range)
SELECT ?model ?repoId ?arch ?estimatedParams
WHERE {
  ?model ex:estimatedParams ?estimatedParams ; ex:repoId ?repoId .
  OPTIONAL { ?model ex:architecture ?arch }
  FILTER (?estimatedParams >= 6000000000 && ?estimatedParams <= 8000000000)
} ORDER BY ?estimatedParams

# Q12  Base model provenance
SELECT ?baseModel (COUNT(?quant) AS ?quantCount)
WHERE { ?quant ex:isQuantizationOf ?baseModel . }
GROUP BY ?baseModel ORDER BY DESC(?quantCount)

# Q13  Vocab size distribution
SELECT ?vocabSize (COUNT(?model) AS ?count)
WHERE { ?model ex:vocabSize ?vocabSize . }
GROUP BY ?vocabSize ORDER BY DESC(?count)

# Q14  Power query: imatrix + VRAM + architecture
SELECT ?repoId ?arch ?quantType ?bitDepth ?estimatedVRAM ?imatrixDataset
WHERE {
  ?model ex:repoId ?repoId ; ex:hasImatrix "true"^^xsd:boolean ; ex:hasVariant ?v .
  ?v ex:quantType ?quantType ; ex:bitDepth ?bitDepth .
  OPTIONAL { ?model ex:architecture     ?arch }
  OPTIONAL { ?v     ex:estimatedVRAM_GB ?estimatedVRAM }
  OPTIONAL { ?model ex:imatrixDataset   ?imatrixDataset }
  FILTER (!BOUND(?estimatedVRAM) || ?estimatedVRAM <= 16.0)
} ORDER BY ?estimatedVRAM
'''

# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    records = scrape()

    print("Writing JSON…   ", end="", flush=True)
    OUTPUT_JSON.write_text(json.dumps(records, indent=2, default=str), encoding="utf-8")
    print(f"{OUTPUT_JSON.stat().st_size // 1024} KB")

    print("Building RDF…   ", end="", flush=True)
    g = build_graph(records)
    g.serialize(destination=str(OUTPUT_TTL), format="turtle")
    print(f"{OUTPUT_TTL.stat().st_size // 1024} KB  ({len(g)} triples)")

    OUTPUT_SPARQL.write_text(SPARQL_QUERIES, encoding="utf-8")
    print(f"SPARQL queries → {OUTPUT_SPARQL}")

    archs = {}
    for r in records:
        a = r.get("architecture") or "Unknown"
        archs[a] = archs.get(a, 0) + 1

    print("\n─── Architecture breakdown ───")
    for a, c in sorted(archs.items(), key=lambda x: -x[1])[:15]:
        print(f"  {a:<45} {c:>5}")

    print(f"\n  imatrix models  : {sum(1 for r in records if r.get('has_imatrix'))}")
    print(f"  GQA models      : {sum(1 for r in records if r.get('uses_gqa'))}")
    print(f"  Unique configs  : {len(_config_cache)}  (base model cache hits saved this many extra fetches)")
    print("\nDone ✓")
