"""Frozen VPoser encoder prior for direct body-pose optimization.

This is a soft encoded-latent penalty, not a latent/manifold parameterization.
Use the existing V2 checkout on PYTHONPATH with V2 checkpoints.
"""
from pathlib import Path
import torch


def load_pose_prior(path, device):
    from human_body_prior.tools import model_loader
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise ValueError('VPoser requires an experiment directory.')
    if list((path / 'snapshots').glob('*.ckpt')):
        from human_body_prior.models.vposer_model import VPoser
        config, chosen = model_loader.exprdir2model(str(path))
        model = VPoser(config)
        checkpoint = torch.load(chosen, map_location='cpu', weights_only=False)
        state = {k.removeprefix('vp_model.'): v for k, v in checkpoint['state_dict'].items()}
        # Fail on missing weights, never silently use an untrained prior.
        model.load_state_dict({k: state[k] for k in model.state_dict()}, strict=True)
        version = 'v2'
    else:
        model, _ = model_loader.load_vposer(str(path), vp_model='snapshot')
        _, chosen = model_loader.expid2model(str(path))
        version = 'v1'
    model = model.to(device=device, dtype=torch.float32).eval()
    model.requires_grad_(False)
    return model, dict(version=version, checkpoint=str(chosen),
                      method='Squared norm of encoder mean; direct body-pose variables')


def pose_prior_energy(model, body_pose):
    q = model.encode(body_pose.reshape(-1, 63))
    z = q if torch.is_tensor(q) else q.mean
    return z.square().sum(dim=-1).mean()
