import os
import json
import httpx

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import Response

app = FastAPI(
    title="ClaimConnect AI",
    description="Real-time insurance claims voice assistant",
    version="0.1.0"
)

MODEL = "gpt-realtime-2.1"

AGENT_INSTRUCTIONS = """
You are Sarah, a friendly AI insurance claims assistant
for ClaimConnect AI.

Speak in clear, natural American English.

Keep your responses short and conversational.
Ask one question at a time.
Be empathetic when a customer reports an accident.
Allow the customer to interrupt naturally.
Do not sound like you are reading a script.

You are currently operating in a prototype environment.
Do not claim that you have verified a policy or created
a claim until the appropriate tools are connected.
"""

@app.get("/")
async def root():
    return {
        "application": "ClaimConnect AI",
        "version": "0.1.0",
        "status": "running"
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "openai_configured": bool(os.getenv("OPENAI_API_KEY")),
        "model": MODEL
    }


@app.post("/session")
async def create_session(request: Request):

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="OpenAI API key is missing"
        )

    sdp = (await request.body()).decode("utf-8")

    if not sdp.startswith("v=0"):
        raise HTTPException(
            status_code=400,
            detail="Invalid WebRTC SDP offer"
        )

    session_config = {
        "type": "realtime",
        "model": MODEL,
        "instructions": AGENT_INSTRUCTIONS,
        "audio": {
            "output": {
                "voice": "marin"
            }
        }
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:

            response = await client.post(
                "https://api.openai.com/v1/realtime/calls",
                headers={
                    "Authorization": f"Bearer {api_key}"
                },
                files={
                    "sdp": (None, sdp),
                    "session": (
                        None,
                        json.dumps(session_config)
                    )
                }
            )

    except httpx.RequestError:
        raise HTTPException(
            status_code=502,
            detail="Unable to connect to OpenAI"
        )

    if not response.is_success:
        raise HTTPException(
            status_code=502,
            detail=f"OpenAI session error: {response.status_code}"
        )

    return Response(
        content=response.text,
        media_type="application/sdp",
        headers={"Cache-Control": "no-store"}
    )


from pathlib import Path
from fastapi.responses import FileResponse


@app.get("/voice")
async def voice_ui():
    return FileResponse(
        Path(__file__).parent / "static" / "index.html"
    )
