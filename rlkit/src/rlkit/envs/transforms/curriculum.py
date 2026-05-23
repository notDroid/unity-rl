from torchrl.envs import Transform
from torchrl.envs.transforms.utils import _set_missing_tolerance


class CurriculumTransform(Transform):
    """
    Tracks episode rewards and ramps up a 'difficulty' float parameter sent to
    Unity via EnvironmentParametersChannel.

    Once the rolling average reward over `window` episodes exceeds `threshold`,
    difficulty increases by `difficulty_step` (capped at 1.0).

    Episode boundaries are detected via _reset() (called by the collector after
    every done=True), not via done signals in _call() which are unreliable due
    to TorchRL's nested tensordict structure ("done" lives at ("next", "done")).
    """

    def __init__(self, env_param_channel, threshold=2.0, difficulty_step=0.1, window=50, verbose=True):
        super().__init__()
        self._channel = env_param_channel
        self._threshold = threshold
        self._difficulty_step = difficulty_step
        self._window = window
        self._verbose = verbose

        self._difficulty = 0.0
        self._episode_rewards = []
        self._current_reward = 0.0
        self._initialized = False  # skip the first reset (env init, not episode end)

        self._channel.set_float_parameter("difficulty", self._difficulty)

    def _call(self, next_tensordict):
        # Reward may be top-level or nested under "next" depending on TorchRL version
        reward = next_tensordict.get("reward", None)
        if reward is None:
            reward = next_tensordict.get(("next", "reward"), None)
        if reward is not None:
            self._current_reward += float(reward.sum())
        return next_tensordict

    forward = _call

    def _reset(self, tensordict, tensordict_reset):
        # Called by collector after every done=True — reliable episode boundary
        if self._initialized:
            self._episode_rewards.append(self._current_reward)
            self._current_reward = 0.0
            self._maybe_advance()
        self._initialized = True

        with _set_missing_tolerance(self, True):
            tensordict_reset = self._call(tensordict_reset)
        return tensordict_reset

    def _maybe_advance(self):
        if len(self._episode_rewards) < self._window:
            return
        avg = sum(self._episode_rewards[-self._window:]) / self._window
        if avg >= self._threshold and self._difficulty < 1.0:
            self._difficulty = min(1.0, self._difficulty + self._difficulty_step)
            self._channel.set_float_parameter("difficulty", self._difficulty)
            if self._verbose:
                n = len(self._episode_rewards)
                print(f"[Curriculum] episode {n}: difficulty -> {self._difficulty:.2f}  (avg reward over last {self._window}: {avg:.3f})")
