"""
Repair the titles in manifest.json using requests, which ships with
its own working certificate bundle. Does not re-download transcripts.
"""

import json
import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}


def get_title(video_id):
    response = requests.get(
        "https://www.youtube.com/oembed",
        params={
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "format": "json",
        },
        headers=HEADERS,
        timeout=15,
    )
    response.raise_for_status()
    return response.json()["title"]


with open("manifest.json", encoding="utf-8") as handle:
    manifest = json.load(handle)

for entry in manifest:
    try:
        entry["title"] = get_title(entry["video_id"])
        print(f"{entry['video_id']}  {entry['title']}")
    except Exception as error:
        print(f"{entry['video_id']}  FAILED: {type(error).__name__}: {error}")

with open("manifest.json", "w", encoding="utf-8") as handle:
    json.dump(manifest, handle, indent=2, ensure_ascii=False)

print("\nmanifest.json updated.")