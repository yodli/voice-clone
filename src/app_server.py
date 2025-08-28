from __future__ import annotations
import io, sys
from pathlib import Path
from typing import List, Optional, Dict

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
import soundfile as sf

# ensure src on path
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from tts_engine import (
    VoiceProfile, load_profile, save_profile, synthesize, PROFILES_DIR, list_base_voices
)

app = FastAPI(title="Offline TTS + Standard Voices")

class SynthesizeReq(BaseModel):
    text: str
    profile_name: Optional[str] = None
    language: str = "en"
    rate: float = 1.0
    pitch_semitones: float = 0.0
    energy_db: float = 0.0
    use_openvoice: bool = True
    ref_wavs: Optional[List[str]] = None
    base_voice_auto: bool = True
    base_voice_id: Optional[str] = None

@app.get("/voices/base")
def voices_base() -> Dict[str, str]:
    return list_base_voices()

@app.post("/synthesize")
def synthesize_api(req: SynthesizeReq):
    if req.profile_name:
        p = load_profile(req.profile_name)
        if not p:
            return JSONResponse({"error": "profile not found"}, status_code=404)
    else:
        p = VoiceProfile(
            name="adhoc",
            language=req.language,
            rate=req.rate,
            pitch_semitones=req.pitch_semitones,
            energy_db=req.energy_db,
            use_openvoice=req.use_openvoice,
            ref_wavs=req.ref_wavs or [],
            base_voice_auto=req.base_voice_auto,
            base_voice_id=req.base_voice_id
        )
    wav, sr, path, meta = synthesize(req.text, p)
    data, _ = sf.read(path, dtype="float32")
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV")
    buf.seek(0)
    headers = {}
    if meta.get("base_voice_used") is not None:
        headers["X-Base-Voice"] = str(meta["base_voice_used"])
    return StreamingResponse(buf, media_type="audio/wav", headers=headers)

@app.post("/profiles/{name}/upload_refs")
async def upload_refs(name: str, files: List[UploadFile] = File(...)):
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, f in enumerate(files, start=1):
        out = PROFILES_DIR / f"{name}_xtts_ref_{i}.wav"
        paths.append(str(out))
        out.write_bytes(await f.read())
    p = load_profile(name) or VoiceProfile(name=name)
    p.ref_wavs = paths
    save_profile(p)
    return {"saved": paths}
