"""Smoke test: Index Jane Eyre (first 10 pages) and run a query."""
import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from openrag.config import OpenRAGConfig
from openrag.pipeline import Pipeline

CONFIG_PATH = Path(__file__).parent / "openrag.toml"
JANE_EYRE = Path(__file__).parent / "Testing-Data" / "jane-eyre-charlotte-bronte.pdf"
TEST_DB = Path(__file__).parent / "data" / "smoke_test.db"

# Clean up previous test
if TEST_DB.exists():
    TEST_DB.unlink()

# Load config and override DB path
config = OpenRAGConfig.from_toml(CONFIG_PATH)
config.db_path = str(TEST_DB)
print(f"Config loaded: model={config.llm.model_path}, db={config.db_path}")

print("\n--- Loading pipeline ---")
t0 = time.perf_counter()
pipeline = Pipeline(config)
pipeline.load()
load_ms = (time.perf_counter() - t0) * 1000
print(f"Pipeline loaded in {load_ms:.0f}ms")

# Index document
print(f"\n--- Indexing: {JANE_EYRE.name} ---")
t0 = time.perf_counter()
doc = pipeline.ingest(JANE_EYRE)
ingest_ms = (time.perf_counter() - t0) * 1000
print(f"Indexed: {doc.filename} | {doc.num_pages} pages | {doc.num_chunks} chunks | {ingest_ms:.0f}ms")

# List documents
docs = pipeline.list_documents()
print(f"Documents in store: {len(docs)}")

# Run queries
QUESTIONS = [
    "Who is Mr. Rochester?",
    "Where does Jane Eyre work as a governess?",
    "What is Lowood Institution?",
]

print("\n--- Running queries ---")
for q in QUESTIONS:
    result = pipeline.query(q)
    t = result.timings
    print(f"\nQ: {q}")
    print(f"A: {result.answer}")
    print(f"   Cache: {result.from_cache} | Chunks: {len(result.chunks)}")
    print(f"   Timings: embed={t.get('embed_query_ms', 0):.0f}ms "
          f"retrieve={t.get('retrieve_ms', 0):.0f}ms "
          f"rerank={t.get('rerank_ms', 0):.0f}ms "
          f"llm={t.get('llm_generate_ms', 0):.0f}ms "
          f"total={t.get('total_ms', 0):.0f}ms")
    if result.token_usage:
        print(f"   Tokens: prompt={result.token_usage.get('prompt_tokens', 0)} "
              f"completion={result.token_usage.get('completion_tokens', 0)}")

pipeline.unload()
print("\n--- Smoke test complete ---")
