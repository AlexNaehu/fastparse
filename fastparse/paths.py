from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
OMNIPARSER_REPO = ROOT / "third_party" / "OmniParser"
DATA = ROOT / "data"
RESULTS = ROOT / "results"

# Pinned upstream revisions so every teammate runs the identical baseline.
OMNIPARSER_COMMIT = "a25511420c0785b4d1b92c0809aabf29cbb01285"
OMNIPARSER_WEIGHTS_REV = "f55d0750e5b94db2125ef0b45b0fa4a85ddc59b4"  # microsoft/OmniParser-v2.0
FLORENCE_PROCESSOR_REPO = "microsoft/Florence-2-base"
FLORENCE_PROCESSOR_REV = "5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac"
FLORENCE_CODE_REV = "f6c1a25888ffc1d945ee8a1a77ac833c7303d46e"  # microsoft/Florence-2-base-ft (remote modeling code)
