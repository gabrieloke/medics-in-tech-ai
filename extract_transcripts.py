"""
Step 1 (v2): Pull transcripts WITH timestamps.

The previous version threw the timing away. This one keeps it, because
timestamps are what turn a source citation into a link that drops the
user at the exact moment in the video, rather than at the start of it.

Writes:
  segments/<video_id>.json   every caption segment with its start time
  manifest.json              video_id, title, url, duration for each episode
"""

import json
import os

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

OUTPUT_DIR = "segments"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}


def get_title(video_id):
    """Fetch the real video title. Uses requests, which has working certificates."""
    response = requests.get(
        "https://www.youtube.com/oembed",
        params={"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"},
        headers=HEADERS,
        timeout=15,
    )
    response.raise_for_status()
    return response.json()["title"]


def get_segments(video_id):
    """
    Fetch captions as a list of {text, start, duration}.

    YouTube gives captions as many small timed pieces. Last time I collapsed
    them into one string and lost the timing. Here each piece is kept whole.
    """
    try:
        fetched = YouTubeTranscriptApi().fetch(video_id)
        return [
            {"text": s.text, "start": round(s.start, 2), "duration": round(s.duration, 2)}
            for s in fetched
        ]
    except AttributeError:
        raw = YouTubeTranscriptApi.get_transcript(video_id)
        return [
            {"text": s["text"], "start": round(s["start"], 2), "duration": round(s["duration"], 2)}
            for s in raw
        ]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    manifest = []
    failures = []

    for position, video_id in enumerate(VIDEO_IDS, start=1):
        print(f"[{position:>2}/{len(VIDEO_IDS)}] {video_id} ...", end=" ", flush=True)
        try:
            title = get_title(video_id)
            segments = get_segments(video_id)
        except Exception as error:
            print(f"FAILED: {type(error).__name__}: {error}")
            failures.append(video_id)
            continue

        with open(os.path.join(OUTPUT_DIR, f"{video_id}.json"), "w", encoding="utf-8") as handle:
            json.dump(segments, handle, indent=2, ensure_ascii=False)

        # Where the last caption ends is a good proxy for episode length
        last = segments[-1]
        duration = round(last["start"] + last["duration"])
        words = sum(len(s["text"].split()) for s in segments)

        manifest.append({
            "video_id": video_id,
            "title": title,
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "duration_seconds": duration,
            "segment_count": len(segments),
            "word_count": words,
        })

        minutes = duration // 60
        print(f"ok, {len(segments):>4} segments, {minutes:>3} min, {title[:45]}")

    with open("manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)

    total_words = sum(item["word_count"] for item in manifest)
    total_minutes = sum(item["duration_seconds"] for item in manifest) // 60
    print(f"\n{len(manifest)} episodes, {total_words:,} words, {total_minutes} minutes of audio.")
    if failures:
        print(f"Failed on {len(failures)}: {failures}")


if __name__ == "__main__":
    main()