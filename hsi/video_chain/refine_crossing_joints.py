"""Use the scorer's posed-skin bone axes throughout motion crossing refine."""
import torch

VERSION = 'scorer_skin_regressed_crossing_v1'


class CrossingJoints:
    """A fixed, differentiable copy of pose_metric's crossing regressor.

    Detect on the detached result and apply the hinge to the live result. FK
    joints remain available for motion preservation and other unrelated losses.
    Float64 matches scoring's regressor and vertex conversion at intersections
    close to the existing 5 mm bone-end exclusion.
    """

    def __init__(self, nverts, device):
        import pose_metric
        regressor = pose_metric.crossing_joint_regressor(nverts)
        if regressor is None:
            raise ValueError(f'No scoring crossing regressor for {nverts} vertices')
        self.regressor = torch.tensor(regressor, dtype=torch.float64, device=device)

    def __call__(self, vertices):
        if vertices.shape[-2:] != (self.regressor.shape[1], 3):
            raise ValueError('Crossing joints require matching posed skin vertices')
        return torch.matmul(self.regressor, vertices.to(dtype=self.regressor.dtype))

    def report(self):
        import pose_metric
        return dict(version=VERSION, joints='pose_metric.crossing_joint_regressor @ posed vertices',
                    dtype='float64', detection_and_loss_share_joints=True,
                    detector_version=pose_metric.CROSSING_VERSION, chains=pose_metric.CHAINS,
                    outer_endpoint_exclusion_m=pose_metric.CROSSING_END_M,
                    internal_joint_exclusion_m=pose_metric.CROSSING_INTERNAL_M)
