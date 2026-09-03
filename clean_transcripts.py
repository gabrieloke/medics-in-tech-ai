"""
Step 2: Cut cleaned transcripts into chunks ready for embedding.

Reads:  transcripts_clean/<video_id>.txt  and  manifest.json
Writes: chunks.jsonl  (one JSON object per line, one line per chunk)

Chunk size 1000 characters with 200 characters of overlap, the same
settings that worked for LabCast. Overlap matters because a sentence
split across a boundary would otherwise be retrievable from neither half.
"""

import json
import os
from collections import Counter

SOURCE_DIR = "transcripts_clean"
CHUNK_SIZE = 1000
OVERLAP = 200


def split_into_chunks(text, size=CHUNK_SIZE, overlap=OVERLAP):
    """
    Slide a window across the text. Where possible, end each chunk at a
    sentence boundary rather than mid word, by looking backwards from the
    cut point for the last full stop.
    """
    chunks = []
    start = 0

    while start < len(text):
        end = start + size

        if end < len(text):
            # Look for a sentence end in the last third of the window
            window = text[start + int(size * 0.66):end]
            last_stop = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
            if last_stop != -1:
                end = start + int(size * 0.66) + last_stop + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        start = end - overlap
        if start < 0:
            start = 0

    return chunks


with open("manifest.json", encoding="utf-8") as handle:
    manifest = json.load(handle)

# Six episodes share the title "The Med Insights News". Left as is, the
# sources list would show six identical rows. Number the duplicates.
title_counts = Counter(item["title"] for item in manifest)
seen = Counter()

records = []

for item in manifest:
    video_id = item["video_id"]
    path = os.path.join(SOURCE_DIR, f"{video_id}.txt")

    if not os.path.exists(path):
        print(f"MISSING: {path}")
        continue

    title = item["title"]
    if title_counts[title] > 1:
        seen[title] += 1
        display_title = f"{title} (part {seen[title]})"
    else:
        display_title = title

    with open(path, encoding="utf-8") as handle:
        text = handle.read()

    chunks = split_into_chunks(text)

    for position, chunk in enumerate(chunks):
        records.append({
            "id": f"{video_id}-{position}",
            "text": chunk,
            "video_id": video_id,
            "episode_title": display_title,
            "url": item["url"],
            "chunk_index": position,
            "chunk_total": len(chunks),
        })

    print(f"{video_id}  {len(text):>7,} chars  {len(chunks):>3} chunks  {display_title[:45]}")

with open("chunks.jsonl", "w", encoding="utf-8") as handle:
    for record in records:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")

average = sum(len(r["text"]) for r in records) // len(records)
print(f"\n{len(records)} chunks written to chunks.jsonl, average {average} characters.")