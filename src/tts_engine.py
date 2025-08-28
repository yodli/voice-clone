from __future__ import annotations
import os, sys, uuid, json
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import List, Optional, Tuple, Dict

import numpy as np
import soundfile as sf
import librosa
import torch

# ---- Windows CUDA 11.8 DLLs (OpenVoice deps) ----
if sys.platform == "win32":
    cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin"
    if os.path.isdir(cuda_bin):
        os.add_dll_directory(cuda_bin)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from TTS.api import TTS  # Coqui XTTS v2
from voice_convert_openvoice import OpenVoiceConverter
from openvoice import se_extractor

ROOT = Path(__file__).resolve().parents[1]
PROFILES_DIR = ROOT / "profiles"
BASE_VOICES_DIR = ROOT / "base_voices"         # put your “standard” WAVs here
MODELS_DIR = ROOT / "models" / "openvoice" / "checkpoints_v2" / "converter"
OUT_DIR = ROOT / "outputs"
PROC_DIR = ROOT / "processed"
for d in [PROFILES_DIR, OUT_DIR, PROC_DIR, BASE_VOICES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

XTTS_MODEL_ID = "tts_models/multilingual/multi-dataset/xtts_v2"
_USE_CUDA = torch.cuda.is_available()

# ---------------- Coqui model ----------------
_model: Optional[TTS] = None
def _load_model() -> TTS:
    global _model
    if _model is None:
        _model = TTS(XTTS_MODEL_ID)                     # do not pass gpu kwarg
        _model.to("cuda" if _USE_CUDA else "cpu")       # modern device select
    return _model

# ---------------- OpenVoice converter ----------------
_converter: Optional[OpenVoiceConverter] = None
def _load_converter() -> OpenVoiceConverter:
    global _converter
    if _converter is None:
        _converter = OpenVoiceConverter(str(MODELS_DIR), device=("cuda:0" if _USE_CUDA else "cpu"))
    return _converter

# ---------------- Profiles ----------------
@dataclass
class VoiceProfile:
    name: str
    language: str = "en"
    rate: float = 1.0
    pitch_semitones: float = 0.0
    energy_db: float = 0.0
    use_openvoice: bool = True
    ref_wavs: List[str] = None

    # base voice selection
    base_voice_auto: bool = True            # auto-pick closest standard voice
    base_voice_id: Optional[str] = None     # manual pick by ID (filename stem)

    # accent control
    use_ref_as_base: bool = False           # if true, feed ref directly to XTTS and skip OpenVoice

    def ensure_refs(self) -> List[str]:
        if self.ref_wavs:
            return [str(Path(p)) for p in self.ref_wavs if Path(p).exists()]
        patt = f"{self.name}_xtts_ref*.wav"
        return sorted([str(p) for p in PROFILES_DIR.glob(patt)])

def save_profile(p: VoiceProfile) -> Path:
    path = PROFILES_DIR / f"{p.name}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(p), f, indent=2)
    return path

def load_profile(name: str) -> Optional[VoiceProfile]:
    path = PROFILES_DIR / f"{name}.json"
    if not path.exists(): return None
    data = json.loads(path.read_text(encoding="utf-8"))
    allowed = {f.name for f in fields(VoiceProfile)}
    data = {k: v for k, v in data.items() if k in allowed}
    return VoiceProfile(**data)

def list_profiles() -> List[str]:
    return sorted([p.stem for p in PROFILES_DIR.glob("*.json")])

# ---------------- Standard voices inventory ----------------
def list_base_voices() -> Dict[str, str]:
    """Return {voice_id: path} for WAVs in base_voices/"""
    items = {}
    for p in sorted(BASE_VOICES_DIR.glob("*.wav")):
        items[p.stem] = str(p)
    return items

_BASE_SE_CACHE = PROC_DIR / "base_voice_se.json"

def _prep16k_mono(wav_path: str, min_sec: float = 0.0) -> str:
    y, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if y.ndim > 1: y = y.mean(axis=1)
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000, res_type="soxr_vhq")
        sr = 16000
    # pad/loop to min_sec voiced length if needed
    if min_sec > 0 and len(y) < max(1, int(min_sec * sr)):
        rep = int(np.ceil((min_sec * sr) / max(1, len(y))))
        y = np.tile(y, rep)[: int(min_sec * sr)]
    out = PROC_DIR / f"prep_{uuid.uuid4().hex}.wav"
    sf.write(out, y.astype(np.float32), sr)
    return str(out)

def _load_base_se_cache() -> Dict[str, List[float]]:
    if _BASE_SE_CACHE.exists():
        try: return json.loads(_BASE_SE_CACHE.read_text())
        except Exception: return {}
    return {}

def _save_base_se_cache(d: Dict[str, List[float]]) -> None:
    _BASE_SE_CACHE.write_text(json.dumps(d))

def _get_base_se_map(device: str) -> Dict[str, np.ndarray]:
    paths = list_base_voices()
    cache = _load_base_se_cache()
    changed = False
    out: Dict[str, np.ndarray] = {}
    for vid, pth in paths.items():
        if vid in cache and Path(pth).exists():
            out[vid] = np.asarray(cache[vid], dtype=np.float32)
            continue
        if Path(pth).exists():
            vec = _compute_se(pth, device)
            cache[vid] = vec.tolist()
            out[vid] = vec
            changed = True
    if changed: _save_base_se_cache(cache)
    return out

def pick_base_voice(profile: VoiceProfile) -> Tuple[Optional[str], Optional[str], Optional[float]]:
    """Return (voice_id, path, similarity). If none available, returns (None, None, None)."""
    device = "cuda:0" if _USE_CUDA else "cpu"
    base_map = list_base_voices()
    if not base_map:
        return (None, None, None)
    if not profile.base_voice_auto and profile.base_voice_id in base_map:
        vid = profile.base_voice_id
        return (vid, base_map[vid], None)
    # auto
    ref_se = _avg_ref_se(profile, device)
    if ref_se is None:
        # fallback: first available
        vid = sorted(base_map.keys())[0]
        return (vid, base_map[vid], None)
    base_se = _get_base_se_map(device)
    if not base_se:
        vid = sorted(base_map.keys())[0]
        return (vid, base_map[vid], None)
    best_id, best_sim = None, -1.0
    for vid, vec in base_se.items():
        sim = _cos_sim(ref_se, vec)
        if sim > best_sim:
            best_id, best_sim = vid, sim
    return (best_id, base_map.get(best_id), best_sim)

# ---------------- DSP helpers ----------------
def _safe_write(y: np.ndarray, sr: int, path: Path) -> None:
    y = np.asarray(y, dtype=np.float32)
    if not np.isfinite(y).all():
        y = np.nan_to_num(y, copy=False)
    peak = np.max(np.abs(y)) if y.size else 0.0
    if peak > 0:
        y = 0.98 * y / peak
    sf.write(str(path), y, sr)

def _apply_time_stretch(y: np.ndarray, sr: int, rate: float) -> np.ndarray:
    if rate == 1.0: return y
    y64 = y.astype(np.float64, copy=False)
    out = librosa.effects.time_stretch(y64, rate=max(0.5, min(2.0, rate)))
    return out.astype(np.float32, copy=False)

def _apply_pitch_shift(y: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    if semitones == 0: return y
    y64 = y.astype(np.float64, copy=False)
    out = librosa.effects.pitch_shift(y64, sr=sr, n_steps=float(semitones))
    return out.astype(np.float32, copy=False)

def _apply_gain_db(y: np.ndarray, db: float) -> np.ndarray:
    if db == 0: return y
    gain = 10 ** (db / 20.0)
    return (y * gain).astype(np.float32, copy=False)

# ---------------- Core Synthesis ----------------
def _choose_speaker_wav_for_xtts(profile: VoiceProfile) -> Tuple[str, dict]:
    """
    Choose the conditioning wav for XTTS.
    If use_ref_as_base=True and a ref exists, prepare and use that directly.
    Otherwise pick a base voice by similarity (or manual).
    """
    refs = profile.ensure_refs()
    if profile.use_ref_as_base and refs:
        ref_prep = _prep16k_mono(refs[0], min_sec=10.0)
        return ref_prep, {"base_voice_used": "REF_AS_BASE", "base_sim": None}

    base_id, base_path, sim = pick_base_voice(profile)
    if base_path:
        return base_path, {"base_voice_used": base_id, "base_sim": sim}

    if refs:
        ref_prep = _prep16k_mono(refs[0], min_sec=10.0)
        return ref_prep, {"base_voice_used": "REF_AS_BASE_FALLBACK", "base_sim": None}

    raise ValueError("No base voices and no reference wavs found.")

def tts_base(text: str, profile: VoiceProfile) -> Tuple[np.ndarray, int, Path, dict]:
    model = _load_model()
    spk_wav, meta = _choose_speaker_wav_for_xtts(profile)
    wav = model.tts(text=text, speaker_wav=spk_wav, language=(profile.language or "en"))
    sr = 24000
    tmp = PROC_DIR / f"base_{uuid.uuid4().hex}.wav"
    _safe_write(np.asarray(wav, dtype=np.float32), sr, tmp)
    meta.update({"speaker_wav_path": spk_wav})
    return np.asarray(wav, dtype=np.float32), sr, tmp, meta

def _flatten_se(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim > 1:
        x = x.squeeze()
    return x.reshape(-1).astype(np.float32, copy=False)

def _compute_se(wav_path: str, device: str) -> np.ndarray:
    conv = _load_converter()
    se, _ = se_extractor.get_se(
        _prep16k_mono(wav_path, min_sec=6.0),
        conv.converter,
        target_dir="processed",
        vad=False,
    )
    se = se.detach().cpu().numpy()
    return _flatten_se(se)          # ensure 1D (256,)

def _avg_ref_se(profile: VoiceProfile, device: str) -> Optional[np.ndarray]:
    refs = profile.ensure_refs()
    if not refs:
        return None
    vecs = []
    for r in refs:
        try:
            v = _compute_se(r, device)
            if v.size > 0:
                vecs.append(v)
        except Exception:
            pass
    if not vecs:
        return None
    d = min(v.size for v in vecs)
    vecs = [v[:d] for v in vecs]
    return np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32, copy=False)

def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = _flatten_se(a)
    b = _flatten_se(b)
    d = min(a.size, b.size)
    if d == 0:
        return 0.0
    a = a[:d]; b = b[:d]
    an = np.linalg.norm(a) + 1e-8
    bn = np.linalg.norm(b) + 1e-8
    return float(np.dot(a, b) / (an * bn))

def voice_convert(src_path: Path, profile: VoiceProfile) -> Path:
    refs = profile.ensure_refs()
    if not refs: return src_path
    conv = _load_converter()
    out_path = OUT_DIR / f"ov_{uuid.uuid4().hex}.wav"
    conv.convert(str(src_path), refs, str(out_path), watermark="@Y0dL1")
    return out_path

def post_fx(y: np.ndarray, sr: int, profile: VoiceProfile) -> np.ndarray:
    y = _apply_time_stretch(y, sr, profile.rate)
    y = _apply_pitch_shift(y, sr, profile.pitch_semitones)
    y = _apply_gain_db(y, profile.energy_db)
    peak = np.max(np.abs(y)) if y.size else 0.0
    if peak > 0: y = 0.98 * y / peak
    return y

def synthesize(text: str, profile: VoiceProfile, use_conversion: Optional[bool] = None) -> Tuple[np.ndarray, int, Path, dict]:
    if not text or not text.strip():
        raise ValueError("Empty text.")

    wav, sr, base_path, meta = tts_base(text, profile)

    # If the reference itself is the base (accent-from-reference mode), skip conversion.
    do_conv = profile.use_openvoice if use_conversion is None else use_conversion
    if profile.use_ref_as_base:
        do_conv = False

    out_path = base_path
    if do_conv:
        out_path = voice_convert(base_path, profile)
        y, sr2 = sf.read(str(out_path), dtype="float32")
        if sr2 != sr:
            y = librosa.resample(y, orig_sr=sr2, target_sr=sr, res_type="soxr_vhq")
        wav = y.astype(np.float32)

    wav = post_fx(wav, sr, profile)
    final_path = OUT_DIR / f"tts_{uuid.uuid4().hex}.wav"
    _safe_write(wav, sr, final_path)
    meta.update({"final_path": str(final_path)})
    return wav, sr, final_path, meta
