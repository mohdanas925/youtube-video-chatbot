from youtube_transcript_api import YouTubeTranscriptApi

video_id = "BgeNDG5jD60"

ytt_api = YouTubeTranscriptApi()

transcript = ytt_api.fetch(video_id, languages=["en"])

transcript_list = transcript.to_raw_data()

transcript_text = " ".join(
    chunk["text"] for chunk in transcript_list
)

print(transcript_text[:1000])