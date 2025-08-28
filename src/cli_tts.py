import argparse
from pathlib import Path
from tts_engine import load_profile, synthesize

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True, help="Text to speak")
    ap.add_argument("--profile", required=True, help="Path to profile JSON")
    ap.add_argument("--out", required=True, help="Output WAV path")
    args = ap.parse_args()

    profile = load_profile(args.profile)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    synthesize(args.text, profile, str(out_path))
    print(f"Wrote {out_path}")

if __name__ == "__main__":
    main()
