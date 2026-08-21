"""손 기하 확인: 손가락 끝이 월드 어느 축을 따라 늘어서 있는지 -> 굴리기 쉬운 축 판정."""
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
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main():
    env_cfg, _ = resolve_task_config(args_cli.task, args_cli.agent)
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = 1
        env = gym.make(args_cli.task, cfg=env_cfg)
        env.reset()
        u = env.unwrapped
        for _ in range(30):                      # 파지 자세로 안정화
            env.step(torch.zeros((1, 16), device=u.device))

        names = [u.hand.body_names[i] for i in u.finger_bodies]
        ft = u.fingertip_pos[0]                  # (4,3) env-local world frame
        obj = u.object_pos[0]
        print("\n[GEOM] fingertip positions (world frame, env-local, m)")
        for n, p in zip(names, ft):
            print(f"   {n:18s} x={p[0]:+.4f}  y={p[1]:+.4f}  z={p[2]:+.4f}")
        print(f"   {'cube center':18s} x={obj[0]:+.4f}  y={obj[1]:+.4f}  z={obj[2]:+.4f}")

        spread = ft.max(dim=0).values - ft.min(dim=0).values
        print(f"\n[GEOM] fingertip spread  x={spread[0]:.4f}  y={spread[1]:.4f}  z={spread[2]:.4f}")
        axis = ["x", "y", "z"][int(torch.argmax(spread[:2]))]   # 수평축 중에서만
        print(f"[GEOM] 손가락이 가장 넓게 늘어선 수평축 = {axis}")
        print(f"[GEOM] => 이 축으로 굴리는 것이 유리할 가능성이 높음 (손가락들이 함께 접선력을 낼 수 있음)")
        env.close()


if __name__ == "__main__":
    main()
