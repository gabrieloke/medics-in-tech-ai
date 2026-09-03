"""
Step 3: Embed the chunks and upload them to Pinecone.

Every guard in this script exists because something went wrong before:
  - checks the index dimension matches the model, since a mismatch
    fails silently at query time rather than loudly here
  - stores the chunk text in metadata, whose omission made LabCast
    return empty answers in production
  - batches uploads, since one large payload was rejected at 4.5MB
  - verifies the final count instead of assuming success
"""

import json
import os
import time

from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone

load_dotenv()

INDEX_NAME = "medics-in-tech"
NAMESPACE = "medics-in-tech"
MODEL = "text-embedding-3-small"
EXPECTED_DIMENSION = 1536
EMBED_BATCH = 100
UPLOAD_BATCH = 50

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
pinecone = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

# Fail early and clearly if the index is not what we expect
existing = [i["name"] for i in pinecone.list_indexes()]
if INDEX_NAME not in existing:
    raise SystemExit(f"Index '{INDEX_NAME}' does not exist. Found: {existing}")

index = pinecone.Index(INDEX_NAME)
described = index.describe_index_stats()
actual_dimension = described.get("dimension")

if actual_dimension != EXPECTED_DIMENSION:
    raise SystemExit(
        f"Dimension mismatch. Index is {actual_dimension}, "
        f"{MODEL} produces {EXPECTED_DIMENSION}. "
        f"Delete the index and recreate it at {EXPECTED_DIMENSION}."
    )

print(f"Index '{INDEX_NAME}' ready, dimension {actual_dimension}.")

# Load the chunks
records = []
with open("chunks.jsonl", encoding="utf-8") as handle:
    for line in handle:
        records.append(json.loads(line))

print(f"Loaded {len(records)} chunks.\n")

# Embed in batches. One API call per 100 chunks rather than per chunk.
vectors = []
for start in range(0, len(records), EMBED_BATCH):
    batch = records[start:start + EMBED_BATCH]
    texts = [record["text"] for record in batch]

    response = openai_client.embeddings.create(model=MODEL, input=texts)

    for record, item in zip(batch, response.data):
        vectors.append({
            "id": record["id"],
            "values": item.embedding,
            "metadata": {
                # The text itself must live here. Without it the app has
                # nothing to send to Claude and answers come back empty.
                "text": record["text"],
                "episode_title": record["episode_title"],
                "video_id": record["video_id"],
                "url": record["url"],
                "deep_link": record["deep_link"],
                "timestamp": record["timestamp"],
                "start_seconds": record["start_seconds"],
                "chunk_index": record["chunk_index"],
            },
        })

    print(f"Embedded {len(vectors)}/{len(records)}")

print(f"\nAll {len(vectors)} embedded, dimension {len(vectors[0]['values'])}.\n")

# Upload in small batches to stay under the payload size limit
for start in range(0, len(vectors), UPLOAD_BATCH):
    batch = vectors[start:start + UPLOAD_BATCH]
    index.upsert(vectors=batch, namespace=NAMESPACE)
    print(f"Uploaded {min(start + UPLOAD_BATCH, len(vectors))}/{len(vectors)}")

# Pinecone indexes asynchronously, so give it a moment before counting
print("\nWaiting for Pinecone to finish indexing ...")
time.sleep(10)

stats = index.describe_index_stats()
count = stats["namespaces"].get(NAMESPACE, {}).get("vector_count", 0)

print(f"\nNamespace '{NAMESPACE}' holds {count} vectors.")
if count == len(records):
    print("Count matches. Upload verified.")
else:
    print(f"Expected {len(records)}. Re-run if this does not settle in a minute.")