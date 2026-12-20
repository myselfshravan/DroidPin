# Launch post drafts

## X / Twitter

I built droid-pin: drop in a 2-hour video, get a full transcript plus frame-accurate SRT subtitles in under a minute.

It rides Groq's Whisper at LPU speed, auto-chunks past the upload cap, and stitches every chunk back onto one timeline. Web UI or one CLI command.

github.com/myselfshravan/DroidPin

## LinkedIn

Transcribing long recordings shouldn't mean babysitting upload limits.

droid-pin takes any audio or video file (meetings, podcasts, lectures, screen recordings) and returns a clean transcript and ready-to-ship SRT/VTT captions, fast.

How it works:
- Video in? It extracts the audio automatically.
- Long file? It slices it into API-sized chunks and fans them through Groq's Whisper large-v3.
- Then it stitches every chunk back onto the original timeline, so the caption at minute 47 really is at minute 47.
- Every transcript lands in a local, searchable SQLite history.

Same engine behind a Streamlit web app and a scriptable CLI: `droid-pin transcribe talk.mp4 -f srt`.

Python, Groq, Streamlit, pydub, ffmpeg. Open source: github.com/myselfshravan/DroidPin
