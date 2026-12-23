"""Setup of a video chain: audit config (setup_path_a) + video frames, camera and evidence (verify_video_contact_reuse.prepare).

    python -m hsi.video_chain.review_contacts <hypothesis dir> <contacts dir> <chain out dir> [--gvhmr-dir <calibrated GVHMR dir>]
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('hypothesis');p.add_argument('contacts');p.add_argument('output');p.add_argument('--gvhmr-dir',type=Path);a=p.parse_args()
    out=Path(a.output).resolve();config=out/'audit_config.json'
    if not config.exists():
        command=[sys.executable,'-m','hsi.video_chain.setup_path_a',a.hypothesis,a.contacts,str(out),'--review-mode','keyframe_first_v1']
        if a.gvhmr_dir:command+=['--gvhmr-dir',str(a.gvhmr_dir)]
        subprocess.run(command,cwd=ROOT,check=True)
    c=json.loads(config.read_text())
    from hsi.video_gen.camera_policy import require_static_camera
    require_static_camera(c['hypothesis_dir'])
    sys.path.insert(0,str(ROOT/'hsi'))
    from verify_video_contact_reuse import prepare
    prepare(c)


if __name__=='__main__':main()
