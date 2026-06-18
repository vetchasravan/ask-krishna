from __future__ import annotations

import os
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from livekit import api

_HERE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(_HERE, ".env"))

LIVEKIT_URL = os.getenv("LIVEKIT_URL", "ws://localhost:7880")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY", "devkey")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET", "secret")
ROOM_NAME = os.getenv("ROOM_NAME", "voice")

app = FastAPI()


@app.get("/token")
async def token() -> dict:
    identity = f"user-{uuid.uuid4().hex[:8]}"
    grant = api.VideoGrants(room_join=True, room=ROOM_NAME)
    jwt = (
        api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity(identity)
        .with_name("You")
        .with_grants(grant)
        .to_jwt()
    )
    return {"token": jwt, "url": LIVEKIT_URL, "room": ROOM_NAME}


app.mount("/", StaticFiles(directory=os.path.join(_HERE, "frontend"), html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
