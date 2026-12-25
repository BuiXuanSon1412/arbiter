"""arbiter.envs"""

import gymnasium as gym

# The env checker assumes scalar rewards.
gym.register("ParityBandit-v0", "arbiter.envs.parity:make_env", disable_env_checker=True)
