
import os
import json
import time
import tempfile

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types

app = FastAPI(title="Gaming Clip AI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://hadisyed077-ad.github.io"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_FILE_SIZE = 100 * 1024 * 1024  # 100 MB

@app.get("/")
def home():
    return {
        "status": "online",
        "message": "Gaming Clip AI backend is running"
    }


@app.post("/analyze")
async def analyze_video(video: UploadFile = File(...)):

    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is not configured"
        )

    allowed_types = [
        "video/mp4",
        "video/webm",
        "video/quicktime",
        "video/x-matroska"
    ]

    if video.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Please upload a supported video file"
        )

    temp_path = None

    try:
        # Save uploaded video temporarily
        suffix = os.path.splitext(video.filename or "clip.mp4")[1]
        if not suffix:
            suffix = ".mp4"

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:
            temp_path = temp_file.name

            total_size = 0

            while True:
                chunk = await video.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Video must be smaller than 100 MB"
                    )

                temp_file.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded video is empty"
            )

        client = genai.Client(api_key=api_key)

        # Upload video to Gemini
        uploaded = client.files.upload(file=temp_path)

        # Wait until Gemini finishes processing the video
        for _ in range(150):
            uploaded = client.files.get(name=uploaded.name)

            state = uploaded.state.name

            if state == "ACTIVE":
                break

            if state == "FAILED":
                raise HTTPException(
                    status_code=422,
                    detail="Gemini could not process this video"
                )

            time.sleep(2)

        else:
            raise HTTPException(
                status_code=408,
                detail="Video processing timed out. Try a shorter video."
            )

        prompt = """
You are an expert gaming highlight analyst.

Analyze BOTH:
1. Visual gameplay: exciting moments, wins, close calls,
   impressive moves, funny events and important reactions.
2. Audio: player reactions, commentary, excitement,
   laughter and important game sounds.

Find the most interesting moments that could work
as short gaming clips.

Return ONLY valid JSON in this exact format:

{
  "highlights": [
    {
      "start": 12.5,
      "end": 25.0,
      "title": "Amazing gaming moment",
      "reason": "Exciting gameplay and audio reaction",
      "visual_score": 9,
      "audio_score": 8
    }
  ]
}

Rules:
- Use timestamps in seconds.
- Start must be before end.
- Each highlight should be at least 5 seconds.
- Do not invent events or audio.
- Return up to 5 highlights.
- Sort highlights by most interesting first.
- If no clear highlights exist, return an empty list.
"""

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                uploaded,
                prompt
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2
            )
        )

        result = json.loads(response.text)

        highlights = result.get("highlights", [])

        clean_highlights = []

        for item in highlights:
            start = float(item["start"])
            end = float(item["end"])

            if start < 0 or end <= start:
                continue

            clean_highlights.append({
                "start": start,
                "end": end,
                "title": str(item.get("title", "Gaming highlight")),
                "reason": str(item.get("reason", "")),
                "visual_score": item.get("visual_score", 0),
                "audio_score": item.get("audio_score", 0)
            })

        return {
            "success": True,
            "message": "Video analysis completed",
            "method": "Visual + Audio AI",
            "highlights": clean_highlights
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {str(error)}"
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        await video.close()
      
