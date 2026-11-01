"""RGB-conditioned action values for a closed-loop source-map controller."""

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.edit_mdp import make_edit_actions


@dataclass(frozen=True)
class EditPolicyConfig:
    grid_hw: tuple = (33, 25)
    levels: tuple = ((2, 2), (3, 3), (5, 5), (9, 7), (17, 13), (33, 25))
    analysis_edge: int = 640
    image_edge: int = 128
    channels: int = 64

    def validate(self):
        if self.analysis_edge < 32 or self.image_edge < 32 or self.channels < 8:
            raise ValueError("Policy image dimensions and channels are too small")

        make_edit_actions(self.grid_hw, self.levels)

    def to_dict(self):
        return asdict(self)


def _value_head(inputs, channels, outputs):
    return nn.Sequential(
        nn.Linear(inputs, channels),
        nn.GELU(),
        nn.Linear(channels, outputs),
    )


class EditValuePolicy(nn.Module):
    """Predict edit rewards and bootstrapped returns; there is no map head."""

    def __init__(self, config=EditPolicyConfig()):
        super().__init__()
        config.validate()
        self.config = config
        actions = make_edit_actions(config.grid_hw, config.levels)
        self.action_count = actions.action_count
        self.geometry_actions = actions.geometry_actions
        self.stop_action = actions.stop_action
        self.register_buffer("basis", torch.from_numpy(actions.basis.copy()))
        self.register_buffer("centers", torch.from_numpy(actions.centers_uv.copy()))
        levels = torch.from_numpy(actions.levels_hw.copy()).float().log2() / 6
        self.register_buffer("level_features", levels)
        self.register_buffer("basis_area", self.basis.sum(dim=-1).clamp_min(1e-8))
        self.register_buffer("basis_squared", self.basis.square().sum(dim=-1))
        height, width = config.grid_hw
        v, u = torch.meshgrid(
            torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij"
        )
        self.register_buffer("material_uv", torch.stack((u, v), dim=0)[None])
        channels = config.channels
        self.photo_encoder = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(48, channels, 3, stride=2, padding=1),
            nn.GELU(),
        )
        self.state_encoder = nn.Sequential(
            nn.Conv2d(10, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
        )
        self.region_values = _value_head(2 * channels + 6, 2 * channels, 8)
        self.aspect_values = _value_head(2 * channels + 2, channels, 4)

    def encode_photo(self, image):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("The policy requires a batch of RGB photographs")

        overview = F.interpolate(
            image,
            size=(self.config.image_edge, self.config.image_edge),
            mode="bilinear",
            align_corners=True,
        )
        encoded = self.photo_encoder(overview).mean(dim=(-2, -1))
        return overview, encoded

    def values_from_features(self, overview, photo_features, mapping, log_aspect, step):
        batch = len(mapping)
        height, width = self.config.grid_hw
        normalized = 2 * mapping / (self.config.analysis_edge - 1) - 1
        source_grid = normalized.reshape(batch, height, width, 2)
        # Sampling is an environment observation, not a differentiable action.
        with torch.no_grad():
            sampled = F.grid_sample(
                overview,
                source_grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )

        support = (source_grid.abs() <= 1).all(dim=-1).to(mapping.dtype)[:, None]
        aspect_plane = log_aspect[:, None, None, None].expand(-1, 1, height, width)
        step_plane = (step / 32)[:, None, None, None].expand(-1, 1, height, width)
        state = torch.cat(
            (
                sampled,
                source_grid.permute(0, 3, 1, 2),
                self.material_uv.expand(batch, -1, -1, -1),
                support,
                aspect_plane,
                step_plane,
            ),
            dim=1,
        )
        state_features = self.state_encoder(state).flatten(2)
        region_features = torch.einsum(
            "mn,bcn->bmc", self.basis / self.basis_area[:, None], state_features
        )
        global_features = photo_features[:, None].expand(-1, len(self.basis), -1)
        metadata = torch.cat((self.centers, self.level_features), dim=-1)
        metadata = metadata[None].expand(batch, -1, -1)
        scalars = torch.stack((log_aspect, step / 32), dim=-1)
        scalars = scalars[:, None].expand(-1, len(self.basis), -1)
        region_input = torch.cat(
            (region_features, global_features, metadata, scalars), dim=-1
        )
        region_values = self.region_values(region_input)
        global_input = torch.cat(
            (
                photo_features,
                state_features.mean(dim=-1),
                torch.stack((log_aspect, step / 32), dim=-1),
            ),
            dim=-1,
        )
        aspect_values = self.aspect_values(global_input)
        stopped = mapping.new_zeros((batch, 1))
        rewards = torch.cat(
            (region_values[..., :4].flatten(1), aspect_values[:, :2], stopped), dim=1
        )
        continuation = torch.cat(
            (region_values[..., 4:].flatten(1), aspect_values[:, 2:], stopped), dim=1
        )
        return rewards, rewards + continuation

    def forward(self, image, mapping, log_aspect, step):
        overview, photo_features = self.encode_photo(image)
        return self.values_from_features(
            overview, photo_features, mapping, log_aspect, step
        )

    def apply_actions(self, mapping, log_aspect, action, step):
        geometry = action < self.geometry_actions
        basis_index = (action // 4).clamp_max(len(self.basis) - 1)
        direction = action % 4
        axis = direction // 2
        sign = torch.where(direction % 2 == 0, 1.0, -1.0)
        displacement = F.one_hot(axis, num_classes=2).to(mapping.dtype)
        displacement = displacement * (sign * step * geometry)[:, None]
        changed = mapping + self.basis[basis_index, :, None] * displacement[:, None]
        aspect_sign = (action == self.geometry_actions).to(mapping.dtype)
        aspect_sign -= (action == self.geometry_actions + 1).to(mapping.dtype)
        aspect = log_aspect + aspect_sign * step / (self.config.analysis_edge - 1)
        return changed, aspect

    def training_rewards(self, mapping, target, log_aspect, target_log_aspect, step):
        """Annotation-derived training rewards; never called by inference."""
        residual = mapping - target
        dot = torch.einsum("mn,bnc->bmc", self.basis, residual)
        amplitude = step[:, None]
        penalty = amplitude.square() * self.basis_squared[None]
        x = 2 * amplitude * dot[..., 0]
        y = 2 * amplitude * dot[..., 1]
        geometry = torch.stack(
            (-x - penalty, x - penalty, -y - penalty, y - penalty), -1
        )
        geometry /= mapping.shape[1]
        aspect_residual = (self.config.analysis_edge - 1) * (
            log_aspect - target_log_aspect
        )
        aspect = torch.stack(
            (
                -2 * step * aspect_residual - step.square(),
                2 * step * aspect_residual - step.square(),
            ),
            dim=-1,
        )
        error = residual.square().sum(dim=-1).mean(dim=-1) + aspect_residual.square()
        rewards = torch.cat(
            (geometry.flatten(1), aspect, mapping.new_zeros((len(mapping), 1))), dim=-1
        )
        return rewards / error.clamp_min(1e-6)[:, None], error


@torch.no_grad()
def rollout_policy(
    policy,
    image,
    *,
    amplitudes=(32, 16, 8, 4, 2, 1, 0.5, 0.25),
    steps_per_amplitude=512,
    return_trace=False,
):
    """Infer a map from RGB and a full-frame initialization, without targets."""
    from oneshotscan.geometry.edit_mdp import frame_map

    if steps_per_amplitude < 1:
        raise ValueError("The action budget must be positive")

    batch = len(image)
    initial = torch.as_tensor(
        frame_map(policy.config.grid_hw, policy.config.analysis_edge),
        dtype=image.dtype,
        device=image.device,
    )
    mapping = initial[None].expand(batch, -1, -1).clone()
    log_aspect = image.new_zeros(batch)
    overview, photo_features = policy.encode_photo(image)
    history = []
    trace = []

    for amplitude in amplitudes:
        if amplitude <= 0:
            raise ValueError("Action amplitudes must be positive")

        active = torch.ones(batch, dtype=torch.bool, device=image.device)
        step = image.new_full((batch,), amplitude)
        applied = torch.zeros(batch, dtype=torch.int64, device=image.device)

        for _ in range(steps_per_amplitude):
            _, values = policy.values_from_features(
                overview, photo_features, mapping, log_aspect, step
            )
            action = values.argmax(dim=-1)
            action = torch.where(active, action, policy.stop_action)
            active &= action != policy.stop_action

            if not active.any():
                break

            mapping, log_aspect = policy.apply_actions(
                mapping, log_aspect, action, step
            )
            applied += active

            if return_trace:
                trace.append({"amplitude": amplitude, "actions": action.cpu().tolist()})

        history.append(
            {
                "amplitude_analysis_px": amplitude,
                "applied_actions": applied.cpu().tolist(),
            }
        )

    return mapping, log_aspect, {"stages": history, "trace": trace}
