"""Isaac Lab 3.0 이식 검증 스크립트 (LEAP Hand reorient).

환경 생성 -> observation/action shape -> pretrained 체크포인트 로딩 -> N 스텝 실행 -> NaN 검사.
공식 scripts/reinforcement_learning/rl_games/play_rl_games.py 의 실행 경로를 그대로 따른다.
"""

import argparse
import contextlib
import math
import os
import sys

import gymnasium as gym
import torch
from rl_games.common import env_configurations, vecenv
from rl_games.common.player import BasePlayer
from rl_games.torch_runner import Runner

from isaaclab.utils.assets import retrieve_file_path

from isaaclab_rl.rl_games import RlGamesGpuEnv, RlGamesVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli

# PLACEHOLDER: Extension template (do not remove this comment)
import LEAP_Isaaclab.tasks  # noqa: F401

with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401

parser = argparse.ArgumentParser(description="Verify the LEAP Hand port on Isaac Lab 3.0.")
parser.add_argument("--task", type=str, default="Isaac-Reorient-Cube-Leap")
parser.add_argument("--agent", type=str, default="rl_games_cfg_entry_point")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--steps", type=int, default=900, help="정책 스텝 수 (30Hz 기준 900 = 30초)")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main():
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        if args_cli.device is not None:
            env_cfg.sim.device = args_cli.device

        print(f"[CHECK] cfg.observation_space = {env_cfg.observation_space}")
        print(f"[CHECK] cfg.action_space      = {env_cfg.action_space}")
        assert env_cfg.observation_space == 96, env_cfg.observation_space
        assert env_cfg.action_space == 16, env_cfg.action_space

        resume_path = retrieve_file_path(args_cli.checkpoint)
        print(f"[CHECK] checkpoint = {resume_path}")

        rl_device = agent_cfg["params"]["config"]["device"]
        clip_obs = agent_cfg["params"]["env"].get("clip_observations", math.inf)
        clip_actions = agent_cfg["params"]["env"].get("clip_actions", math.inf)

        env = gym.make(args_cli.task, cfg=env_cfg)
        print(f"[CHECK] env.observation_space = {env.observation_space}")
        print(f"[CHECK] env.action_space      = {env.action_space}")

        env = RlGamesVecEnvWrapper(env, rl_device, clip_obs, clip_actions)
        vecenv.register(
            "IsaacRlgWrapper",
            lambda config_name, num_actors, **kwargs: RlGamesGpuEnv(config_name, num_actors, **kwargs),
        )
        env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kwargs: env})

        agent_cfg["params"]["load_checkpoint"] = True
        agent_cfg["params"]["load_path"] = resume_path
        agent_cfg["params"]["config"]["num_actors"] = env.unwrapped.num_envs

        runner = Runner()
        runner.load(agent_cfg)
        agent: BasePlayer = runner.create_player()
        agent.restore(resume_path)
        agent.reset()
        print("[CHECK] checkpoint restored OK")

        obs = env.reset()
        if isinstance(obs, dict):
            obs = obs["obs"]
        print(f"[CHECK] reset obs shape = {tuple(obs.shape)}")
        assert obs.shape[-1] == 96, obs.shape

        _ = agent.get_batch_size(obs, 1)
        if agent.is_rnn:
            agent.init_rnn()
            print("[CHECK] RNN state initialised (GRU policy)")

        nan_obs = nan_act = 0
        rew_sum = 0.0
        n_done = 0
        for i in range(args_cli.steps):
            with torch.inference_mode():
                obs_t = agent.obs_to_torch(obs)
                actions = agent.get_action(obs_t, is_deterministic=agent.is_deterministic)
                if i == 0:
                    print(f"[CHECK] action shape = {tuple(actions.shape)}")
                    assert actions.shape[-1] == 16, actions.shape
                    print(f"[CHECK] first obs[:8]    = {obs_t.flatten()[:8].tolist()}")
                    print(f"[CHECK] first action[:8] = {actions.flatten()[:8].tolist()}")
                nan_act += int(torch.isnan(actions).any())
                obs, rew, dones, _ = env.step(actions)
                if isinstance(obs, dict):
                    obs = obs["obs"]
                nan_obs += int(torch.isnan(obs).any())
                rew_sum += float(rew.mean())
                n_done += int(dones.sum())
                if agent.is_rnn and agent.states is not None and len(dones) > 0:
                    for s in agent.states:
                        s[:, dones, :] = 0.0

        print(f"[RESULT] steps={args_cli.steps} nan_obs={nan_obs} nan_act={nan_act} "
              f"mean_reward={rew_sum / max(args_cli.steps, 1):.4f} resets={n_done}")
        assert nan_obs == 0 and nan_act == 0, "NaN detected"
        print("[RESULT] PORT VERIFICATION PASSED")
        env.close()


if __name__ == "__main__":
    main()
