from __future__ import annotations
import os, sys
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
if sys.platform == "win32":
    cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin"
    if os.path.isdir(cuda_bin):
        os.add_dll_directory(cuda_bin)

from pathlib import Path
from typing import List, Optional
import numpy as np
import soundfile as sf
import librosa
import torch

from openvoice.api import ToneColorConverter
from openvoice import se_extractor


def _assert_exists(p: str | Path):
    if not Path(p).exists():
        raise FileNotFoundError(f"Missing: {p}")

def _avg_tensors(tensors: List[torch.Tensor]) -> torch.Tensor:
    return torch.stack(tensors, 0).mean(0) if len(tensors) > 1 else tensors[0]

def _prep16k_mono(in_path: str | Path, min_sec: float = 6.0, top_db: float = 40.0) -> str:
    """16 kHz mono, trim silence, then loop content until >= min_sec."""
    in_path = str(in_path)
    y, sr = sf.read(in_path, always_2d=False, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000, res_type="soxr_vhq")
        sr = 16000
    if y.size:
        yt, _ = librosa.effects.trim(y, top_db=top_db)
        if yt.size:
            y = yt
    target_len = int(min_sec * sr)
    if y.size == 0:
        y = np.zeros(target_len, dtype=np.float32)
    elif y.size < target_len:
        reps = int(np.ceil(target_len / y.size))
        y = np.tile(y, reps)[:target_len]
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0:
        y = 0.98 * y / peak
    out_dir = Path("processed"); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (Path(in_path).stem + "_prep16k.wav")
    sf.write(out_path, y.astype(np.float32), sr)
    return str(out_path)

class OpenVoiceConverter:
    def __init__(self, converter_dir: str | Path, device: Optional[str] = None):
        cdir = Path(converter_dir)
        cfg, ckpt = cdir / "config.json", cdir / "checkpoint.pth"
        _assert_exists(cfg); _assert_exists(ckpt)
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.converter = ToneColorConverter(str(cfg), device=self.device)
        self.converter.load_ckpt(str(ckpt))

    def _extract_se(self, wav_path: str | Path, vad: bool = True) -> torch.Tensor:
        prep = _prep16k_mono(wav_path, min_sec=6.0)
        try:
            se, _ = se_extractor.get_se(prep, self.converter, target_dir="processed", vad=vad)
        except NotImplementedError:
            se, _ = se_extractor.get_se(prep, self.converter, target_dir="processed", vad=not vad)
        return se.to(self.device)

    def _extract_se_multi(self, wav_paths: List[str | Path]) -> torch.Tensor:
        return _avg_tensors([self._extract_se(p, vad=True) for p in wav_paths])

    def convert(self, src_wav: str | Path, ref_wavs: List[str | Path], out_wav: str | Path,
                watermark: Optional[str] = None) -> str:
        # Use prepped source for both SE and conversion I/O
        work_src = _prep16k_mono(src_wav, min_sec=6.0)
        for p in [work_src] + list(ref_wavs):
            _assert_exists(p)
        src_se = self._extract_se(work_src, vad=True)
        tgt_se = self._extract_se_multi(ref_wavs)
        with torch.no_grad():
            self.converter.convert(
                audio_src_path=work_src,
                src_se=src_se,
                tgt_se=tgt_se,
                output_path=str(out_wav),
                message=(watermark or "@MyShell"),  # ensure non-empty
            )
        y, sr = sf.read(out_wav, dtype="float32", always_2d=False)
        if not np.isfinite(y).all() or np.max(np.abs(y)) == 0.0:
            raise RuntimeError("OpenVoice conversion produced silence.")
        return str(out_wav)
