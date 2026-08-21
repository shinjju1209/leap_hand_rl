"""LEAP Hand 90-degree tumble environment.

z축 스핀(leap_hand_reorient)과 달리 큐브를 수평축으로 굴려 윗면을 바꾼다.
관측/행동 차원은 동일(96/16)하므로 두 정책을 같은 인터페이스로 스위칭할 수 있다.
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

tumble_task_entry = "LEAP_Isaaclab.tasks.leap_hand_tumble"

gym.register(
    id="Isaac-Tumble-Cube-Leap",
    entry_point=f"{tumble_task_entry}.tumble_env:TumbleEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.leap_hand_tumble_env_cfg:LeapHandTumbleEnvCfg",
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_cfg.yaml",
    },
)
