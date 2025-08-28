import os, sys, json
from pathlib import Path
import streamlit as st
import numpy as np
import soundfile as sf

# ensure src on path
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from tts_engine import (
    VoiceProfile, list_profiles, load_profile, save_profile,
    synthesize, PROFILES_DIR, BASE_VOICES_DIR, list_base_voices, pick_base_voice
)

st.set_page_config(page_title="Offline TTS · Standard Voices", layout="centered")
st.title("Offline TTS with Standard-Voice Selection + Mimic")

# ----- Profile -----
existing = ["<new>"] + list_profiles()
sel = st.selectbox("Profile", existing, index=0)
if sel == "<new>":
    name = st.text_input("New profile name", value="my_voice")
    prof = VoiceProfile(name=name)
else:
    prof = load_profile(sel)
    if prof is None:
        st.stop()

c1, c2, c3 = st.columns(3)
with c1:  prof.language = st.selectbox("Language", ["en"], index=0)
with c2:  prof.rate = st.slider("Rate", 0.7, 1.3, prof.rate, 0.01)
with c3:  prof.pitch_semitones = st.slider("Pitch (st)", -6, 6, int(prof.pitch_semitones), 1)
prof.energy_db = st.slider("Energy (dB)", -20, 20, int(prof.energy_db), 1)
prof.use_openvoice = st.checkbox("Use OpenVoice timbre conversion", value=prof.use_openvoice)

# ----- Standard voices inventory -----
st.subheader("Standard voices")
st.caption(f"Place WAV files in: {BASE_VOICES_DIR}")
base_map = list_base_voices()
mode = st.radio("Selection mode", ["Auto (closest to your refs)", "Manual"], index=0)
prof.base_voice_auto = (mode.startswith("Auto"))
if prof.base_voice_auto:
    if st.button("Run auto-match now"):
        vid, vpath, sim = pick_base_voice(prof)
        if vpath:
            st.success(f"Auto picked: {vid} (sim={None if sim is None else round(sim,3)})")
        else:
            st.warning("No standard voices found. Add WAVs to base_voices/.")
else:
    choices = ["<none>"] + list(base_map.keys())
    sel_vid = st.selectbox("Choose base voice", choices, index=0 if prof.base_voice_id is None else max(1, choices.index(prof.base_voice_id)) if prof.base_voice_id in choices else 0)
    prof.base_voice_id = None if sel_vid == "<none>" else sel_vid

# ----- Reference voice -----
st.subheader("Reference voice for timbre")
st.caption("Upload 1–3 clean WAVs of your target voice. They are stored in /profiles.")
up = st.file_uploader("Add reference WAV(s)", type=["wav"], accept_multiple_files=True)
if up:
    saved = []
    for i, f in enumerate(up, start=1):
        out = Path(PROFILES_DIR) / f"{prof.name}_xtts_ref_{i}.wav"
        out.write_bytes(f.read())
        saved.append(str(out))
    prof.ref_wavs = saved
if st.button("Save profile"):
    save_profile(prof)
    st.success(f"Saved {prof.name}")

# ----- Synthesis -----
st.subheader("Synthesize")
text = st.text_area("Text", value="This is a prophetic, dystopian vision of the future by the lesser known Stephen Vincent Benét. It’s hard to believe that this story is nearly ninety years old when it feels so modern in it’s concepts and predictions of technology. In this story a young man chooses to leave his tribe and explore ‘The Place of the Gods’, but the Gods are revealed to be not what they seem.", height=120)
if st.button("Preview"):
    try:
        wav, sr, out_path, meta = synthesize(text, prof)
        st.audio(out_path.as_posix(), format="audio/wav")
        y, sr2 = sf.read(out_path, dtype="float32")
        st.json({
            "path": str(out_path),
            "sr": sr2,
            "duration_sec": round(len(y)/sr2, 3),
            "peak": float(np.max(np.abs(y))),
            "base_voice_used": meta.get("base_voice_used"),
            "speaker_wav_path": meta.get("speaker_wav_path"),
            "similarity": meta.get("base_sim"),
        })
    except Exception as e:
        st.error(str(e))
