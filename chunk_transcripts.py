"""
Step 2: Chunk from timestamped segments, cleaning as we go.

Reads:  segments/<video_id>.json  and  manifest.json
Writes: chunks.jsonl  (one JSON object per line, one line per chunk)

Chunks are built by accumulating consecutive caption segments until we
reach roughly 1000 characters. The start time of the first segment in
each chunk becomes that chunk's timestamp, which is what turns a source
citation into a link that opens the video at the right moment.
"""

import json
import os
import re
from collections import Counter

SEGMENT_DIR = "segments"
CHUNK_SIZE = 1000
OVERLAP_SEGMENTS = 3
MIN_SEGMENTS = 10

ARTEFACTS = [
    r"\[Music\]", r"\[Applause\]", r"\[Laughter\]",
    r"\[Silence\]", r"\[Inaudible\]", r"\[__\]", r">>",
]


def clean(text):
    """Mechanical cleanup only. Nothing is added, nothing is rephrased."""
    for pattern in ARTEFACTS:
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    # Auto captions repeat a word when the scrolling display overlaps
    text = re.sub(r"\b(\w+)( \1\b)+", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([.,!?])", r"\1", text)
    return text.strip()


def timestamp_label(seconds):
    """847 becomes 14:07, for display in the sources list."""
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def build_chunks(segments):
    """
    Walk the segments, accumulating text until the chunk is full.
    Overlap is handled by stepping back a few segments each time, so a
    thought split across a boundary is still findable from both sides.
    """
    chunks = []
    index = 0

    while index < len(segments):
        buffer = []
        length = 0
        start_time = segments[index]["start"]
        cursor = index

        while cursor < len(segments) and length < CHUNK_SIZE:
            piece = segments[cursor]["text"]
            buffer.append(piece)
            length += len(piece) + 1
            cursor += 1

        text = clean(" ".join(buffer))
        if text:
            chunks.append({"text": text, "start": start_time})

        if cursor >= len(segments):
            break
        index = max(cursor - OVERLAP_SEGMENTS, index + 1)

    return chunks


with open("manifest.json", encoding="utf-8") as handle:
    manifest = json.load(handle)

# Two titles differ only by a double space. Without this, Python treats
# them as different strings, splitting one group into two and restarting
# the part numbering, so you end up with two episodes both called part 1.
for item in manifest:
    item["title"] = re.sub(r"\s+", " ", item["title"]).strip()

# Six episodes share the title "The Med Insights News". Left alone, the
# sources list would show identical rows. Number the duplicates.
title_counts = Counter(item["title"] for item in manifest)
seen = Counter()

records = []
skipped = []

for item in manifest:
    video_id = item["video_id"]
    path = os.path.join(SEGMENT_DIR, f"{video_id}.json")

    if not os.path.exists(path):
        skipped.append((video_id, "no segment file"))
        continue

    with open(path, encoding="utf-8") as handle:
        segments = json.load(handle)

    if len(segments) < MIN_SEGMENTS:
        skipped.append((video_id, f"only {len(segments)} segments"))
        continue

    title = item["title"]
    if title_counts[title] > 1:
        seen[title] += 1
        display_title = f"{title} (part {seen[title]})"
    else:
        display_title = title

    chunks = build_chunks(segments)

    for position, chunk in enumerate(chunks):
        start = int(chunk["start"])
        records.append({
            "id": f"{video_id}-{position}",
            "text": chunk["text"],
            "video_id": video_id,
            "episode_title": display_title,
            "url": item["url"],
            "start_seconds": start,
            "timestamp": timestamp_label(start),
            "deep_link": f"{item['url']}&t={start}s",
            "chunk_index": position,
            "chunk_total": len(chunks),
        })

    print(f"{video_id}  {len(segments):>4} segments  {len(chunks):>3} chunks  {display_title[:42]}")

with open("chunks.jsonl", "w", encoding="utf-8") as handle:
    for record in records:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")

episodes = len({r["video_id"] for r in records})
average = sum(len(r["text"]) for r in records) // len(records)
print(f"\n{len(records)} chunks from {episodes} episodes, average {average} characters.")
print(f"Sample deep link: {records[5]['deep_link']}")

if skipped:
    print(f"\nSkipped {len(skipped)}:")
    for video_id, reason in skipped:
        print(f"  {video_id}  {reason}")