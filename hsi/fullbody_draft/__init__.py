"""Opt-in authored full-body S3; isolated from the running canonical v1 batch."""
import sys
from pathlib import Path

# Legacy math helpers use sibling imports. Keep compatibility local to this
# opt-in package instead of editing helpers used by the active batch.
_workflow = str(Path(__file__).resolve().parents[1])
if _workflow not in sys.path:
    sys.path.insert(0, _workflow)
