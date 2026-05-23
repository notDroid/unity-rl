from rlkit.envs.transforms import append_batch_transform, InvertibleCatTensors, RenameAction, SoftResetWrapper, CurriculumTransform
from torchrl.envs.transforms import ExcludeTransform, ClipTransform
from torchrl.envs import Transform
from torchrl.envs.transforms.utils import _set_missing_tolerance

from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel

from .env_utils import create_unity_env, make_env

REGISTERED_NAME = "FloorIsLava"

# Keys that are env-level scalars in ML-Agents single-agent envs.
# They need to be unsqueezed to (1,) so the batch_size=[1] metadata is
# consistent with the actual tensor shapes.
_SCALAR_ENV_KEYS = ["done", "terminated", "truncated", "reward", "group_reward"]


class EnsureBatchDim(Transform):
    """
    Unsqueezes scalar env-level tensors (done, reward, etc.) to shape (1,).
    Needed for single-agent Unity envs where these signals are scalar () but
    per-agent observations are already batched to (1, ...).
    """
    def _call(self, tensordict):
        for key in _SCALAR_ENV_KEYS:
            val = tensordict.get(key, None)
            if val is not None and val.ndim == 0:
                tensordict.set(key, val.unsqueeze(0))
        return tensordict

    forward = _call

    def _reset(self, tensordict, tensordict_reset):
        with _set_missing_tolerance(self, True):
            tensordict_reset = self._call(tensordict_reset)
        return tensordict_reset


def create_base_floorlava_env(path=None, graphics=False, **kwargs):
    registered_name = None if path else REGISTERED_NAME
    env = create_unity_env(path=path, registered_name=registered_name, graphics=graphics, **kwargs)
    env = append_batch_transform(env)

    # Ensure env-level scalar signals are (1,) not () for single-agent envs
    env = env.append_transform(EnsureBatchDim())

    env = env.append_transform(
        InvertibleCatTensors(in_keys=env.observation_keys, out_key="observation")
    )
    env = env.append_transform(
        ExcludeTransform("group_reward")
    )
    env = env.append_transform(
        RenameAction(env.action_key, "action")
    )
    env = env.append_transform(
        ClipTransform(in_keys=["observation"], low=-10.0, high=10.0)
    )

    return env


def create_curriculum_floorlava_env(path=None, graphics=False, time_scale=1,
                                     threshold=2.0, difficulty_step=0.1,
                                     window=50, verbose=True, **kwargs):
    """
    Floor Is Lava env with automatic curriculum.

    Difficulty (0→1) is sent to Unity via EnvironmentParametersChannel.
    It ramps up whenever the rolling average episode reward exceeds `threshold`.

    Args:
        threshold:       avg episode reward needed to advance difficulty
        difficulty_step: how much difficulty increases each advancement (default 0.1 = 10 steps to max)
        window:          number of episodes to average over
    """
    env_param_channel = EnvironmentParametersChannel()
    side_channels = kwargs.pop("side_channels", [])
    side_channels.append(env_param_channel)

    env = make_env(
        create_base_floorlava_env,
        path, graphics, time_scale,
        use_soft_reset=True,
        side_channels=side_channels,
        **kwargs
    )

    env = env.append_transform(
        CurriculumTransform(
            env_param_channel=env_param_channel,
            threshold=threshold,
            difficulty_step=difficulty_step,
            window=window,
            verbose=verbose,
        )
    )

    return env
