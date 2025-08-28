from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from pathlib import Path
import io, json, os, soundfile as sf

from tts_engine import (
    VoiceProfile,
    load_profile,
    save_profile,
    synthesize,
    get_device,
    get_model_id,
    prepare_reference_for_xtts,
)

PROFILES_DIR = Path("profiles")
OUTPUT_DIR = Path("output")
PROFILES_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Neutral Indian TTS API — v2 Baseline")

class SynthesisRequest(BaseModel):
    text: str
    profile_name: str

@app.get("/health")
def health():
    return {"status": "ok", "device": get_device(), "model": get_model_id()}

@app.get("/profiles")
def list_profiles():
    out = []
    for p in PROFILES_DIR.glob("*.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            out.append({"name": data.get("name", p.stem), "file": p.name})
        except Exception:
            pass
    return out

@app.get("/profiles/{name}")
def get_profile(name: str):
    p = PROFILES_DIR / f"{Path(name).stem}.json"
    if not p.exists():
        raise HTTPException(404, "Profile not found")
    return json.loads(p.read_text(encoding="utf-8"))

@app.post("/profiles")
def create_or_update_profile(profile: dict):
    try:
        vp = VoiceProfile.from_json(profile)
    except TypeError as e:
        raise HTTPException(400, f"Invalid profile fields: {e}")
    path = PROFILES_DIR / f"{Path(vp.name).stem}.json"
    save_profile(vp, str(path))
    return {"saved": path.name}

@app.post("/profiles/{name}/reference-audio")
async def upload_reference(name: str, file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[-1].lower().strip(".")
    if ext not in {"wav", "mp3", "flac", "m4a"}:
        raise HTTPException(400, "Unsupported format")
    raw_path = PROFILES_DIR / f"{Path(name).stem}_ref_raw.{ext}"
    data = await file.read()
    with open(raw_path, "wb") as f:
        f.write(data)

    try:
        prepped = prepare_reference_for_xtts(str(raw_path))
    except Exception as e:
        raise HTTPException(400, f"Reference prep failed: {e}")

    prof_path = PROFILES_DIR / f"{Path(name).stem}.json"
    profile = load_profile(str(prof_path)) if prof_path.exists() else VoiceProfile(name=name)
    profile.reference_audio_path = prepped
    save_profile(profile, str(prof_path))
    return {"reference_saved": str(prepped)}

@app.post("/synthesize")
def api_synthesize(req: SynthesisRequest):
    prof_path = PROFILES_DIR / f"{Path(req.profile_name).stem}.json"
    if not prof_path.exists():
        raise HTTPException(404, "Profile not found")
    profile = load_profile(str(prof_path))

    if not req.text.strip():
        raise HTTPException(400, "Text is empty")
    if not profile.reference_audio_path or not Path(profile.reference_audio_path).exists():
        raise HTTPException(400, "Profile missing reference_audio_path")

    wav = synthesize(req.text, profile)
    buf = io.BytesIO()
    sr = 24000
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return StreamingResponse(buf, media_type="audio/wav",
                             headers={"Content-Disposition": 'inline; filename="speech.wav"'})
