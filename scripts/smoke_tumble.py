"""텀블 태스크 스모크 테스트: 환경 생성 -> 랜덤 정책 200스텝 -> 보상/종료 통계."""
import argparse, contextlib, sys
import gymnasium as gym, torch
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli

# PLACEHOLDER: Extension template (do not remove this comment)
import LEAP_Isaaclab.tasks  # noqa: F401
with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Tumble-Cube-Leap")
parser.add_argument("--agent", type=str, default="rl_games_cfg_entry_point")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=200)
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main():
    env_cfg, _ = resolve_task_config(args_cli.task, args_cli.agent)
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        print(f"[CHECK] rotation_axis={env_cfg.rotation_axis}  rotation_steps={env_cfg.rotation_steps}"
              f"  -> {360/env_cfg.rotation_steps:.0f}deg/step")
        print(f"[CHECK] obs={env_cfg.observation_space}  act={env_cfg.action_space}")
        assert env_cfg.observation_space == 96 and env_cfg.action_space == 16

        env = gym.make(args_cli.task, cfg=env_cfg)
        obs, _ = env.reset()
        o = obs["policy"]
        print(f"[CHECK] reset obs {tuple(o.shape)}")
        u = env.unwrapped
        print(f"[CHECK] rot_axis[0]={u.rot_axis[0].tolist()}  prev_rot_dist init={u.prev_rot_dist.mean():.4f} rad")

        rew_sum = 0.0; nan = 0; term = 0; trunc = 0; succ0 = u.successes.clone()
        for _ in range(args_cli.steps):
            a = torch.rand((u.num_envs, 16), device=u.device) * 2 - 1
            obs, rew, terminated, truncated, _ = env.step(a)
            nan += int(torch.isnan(rew).any() or torch.isnan(obs["policy"]).any())
            rew_sum += float(rew.mean()); term += int(terminated.sum()); trunc += int(truncated.sum())

        print(f"[RESULT] steps={args_cli.steps} mean_reward={rew_sum/args_cli.steps:.3f} "
              f"nan={nan} terminated={term} truncated={trunc}")
        print(f"[RESULT] successes total={int((u.successes-succ0).sum())}  "
              f"prev_rot_dist mean={u.prev_rot_dist.mean():.4f}")
        assert nan == 0, "NaN detected"
        print("[RESULT] TUMBLE SMOKE TEST PASSED")
        env.close()


if __name__ == "__main__":
    main()
