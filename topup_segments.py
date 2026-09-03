"""
Fetch any episode missing from segments/, checking against the full
video ID list rather than the manifest, and repair the manifest too.

Safe to run repeatedly. Only fetches what is genuinely absent.
"""

import json
import os
import time

import requests
from youtube_transcript_api import YouTubeTranscriptApi

VIDEO_IDS = [
    "6jUbNRgax3U", "QexHf6c-sPQ", "V0PwlJhtRPM", "zzYZp0qIPZg",
    "vznhr_xFPdY", "8dGdGoTXqbc", "6Zx3Yrl9ugw", "9T7zunWshxQ",
    "z2mdjUgSjMM", "nK3Atjh6kS8", "uGBDGNL2TCY", "Ff2GpfTUHpE",
    "IiF-aaEaGUI", "eQFX7as-6ss", "qfLmg6x1FCA", "sdIjBEXV_1E",
    "1UZw0P3JIk0", "lzkNbQkTB3E", "qvL4RiN0yOI", "nNGgs6uL0Bk",
    "uHWpjdgMqrQ", "6HQlHdCCpTE", "GKyGfT01BrE",
]

SEGMENT_DIR = "segments"
PAUSE_SECONDS = 20
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}

os.makedirs(SEGMENT_DIR, exist_ok=True)


def has_segments(video_id):
    """A real episode is many kilobytes. Anything tiny is a failed stub."""
    path = os.path.join(SEGMENT_DIR, f"{video_id}.json")
    return os.path.exists(path) and os.path.getsize(path) > 1024


def get_title(video_id):
    response = requests.get(
        "https://www.youtube.com/oembed",
        params={"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"},
        headers=HEADERS,
        timeout=15,
    )
    response.raise_for_status()
    return response.json()["title"]


missing = [v for v in VIDEO_IDS if not has_segments(v)]

if not missing:
    print("All 23 episodes have segments.")
else:
    print(f"{len(missing)} missing: {missing}")
    print(f"Pausing {PAUSE_SECONDS}s between each.\n")

    for position, video_id in enumerate(missing, start=1):
        print(f"[{position}/{len(missing)}] {video_id} ...", end=" ", flush=True)
        try:
            fetched = YouTubeTranscriptApi().fetch(video_id)
            segments = [
                {"text": s.text, "start": round(s.start, 2), "duration": round(s.duration, 2)}
                for s in fetched
            ]
        except Exception as error:
            print(f"FAILED: {type(error).__name__}")
            if position < len(missing):
                time.sleep(PAUSE_SECONDS)
            continue

        with open(os.path.join(SEGMENT_DIR, f"{video_id}.json"), "w", encoding="utf-8") as handle:
            json.dump(segments, handle, indent=2, ensure_ascii=False)
        print(f"ok, {len(segments)} segments")

        if position < len(missing):
            time.sleep(PAUSE_SECONDS)

# Rebuild the manifest so it lists every episode that now has segments
existing = {}
if os.path.exists("manifest.json"):
    with open("manifest.json", encoding="utf-8") as handle:
        existing = {item["video_id"]: item for item in json.load(handle)}

manifest = []
for video_id in VIDEO_IDS:
    if not has_segments(video_id):
        continue

    if video_id in existing:
        manifest.append(existing[video_id])
        continue

    with open(os.path.join(SEGMENT_DIR, f"{video_id}.json"), encoding="utf-8") as handle:
        segments = json.load(handle)

    try:
        title = get_title(video_id)
    except Exception:
        title = f"Untitled ({video_id})"

    last = segments[-1]
    manifest.append({
        "video_id": video_id,
        "title": title,
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "duration_seconds": round(last["start"] + last["duration"]),
        "segment_count": len(segments),
        "word_count": sum(len(s["text"].split()) for s in segments),
    })

with open("manifest.json", "w", encoding="utf-8") as handle:
    json.dump(manifest, handle, indent=2, ensure_ascii=False)

print(f"\nmanifest.json now lists {len(manifest)} of {len(VIDEO_IDS)} episodes.")