# --------------------------------------------------------
# LEAP Hand: Low-Cost, Efficient, and Anthropomorphic Hand for Robot Learning
# https://arxiv.org/abs/2309.06440
# Copyright (c) 2025 Kenneth Shaw, Sri Anumakonda
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Based on:
# https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks/isaaclab_tasks/direct/inhand_manipulation/inhand_manipulation_env.py
# --------------------------------------------------------

from __future__ import annotations

import numpy as np
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING
import sys
import math

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import quat_conjugate, quat_from_angle_axis, quat_mul, sample_uniform, saturate
import time
if TYPE_CHECKING:
    from LEAP_Isaaclab.tasks.leap_hand_tumble.leap_hand_tumble_env_cfg import LeapHandTumbleEnvCfg

from LEAP_Isaaclab.utils import adr_utils, obs_utils
from LEAP_Isaaclab.utils.adr import LeapHandADR

class TumbleEnv(DirectRLEnv):
    cfg: LeapHandTumbleEnvCfg

    def __init__(self, cfg: LeapHandTumbleEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.num_hand_dofs = self.hand.num_joints

        # buffers for position targets
        self.hand_dof_targets = torch.zeros((self.num_envs, self.num_hand_dofs), dtype=torch.float, device=self.device)
        self.prev_targets = torch.zeros((self.num_envs, self.num_hand_dofs), dtype=torch.float, device=self.device)
        self.cur_targets = torch.zeros((self.num_envs, self.num_hand_dofs), dtype=torch.float, device=self.device)

        # list of actuated joints
        self.actuated_dof_indices = [self.hand.joint_names.index(j) for j in self.cfg.actuated_joint_names]
        self.actuated_dof_indices.sort()

        # finger bodies
        self.finger_bodies = list()
        for body_name in self.cfg.fingertip_body_names:
            self.finger_bodies.append(self.hand.body_names.index(body_name))
        self.finger_bodies.sort()
        self.num_fingertips = len(self.finger_bodies)
        
        # joint limits
        joint_pos_limits = self.hand.data.joint_limits.torch.to(self.device)
        self.hand_dof_lower_limits = joint_pos_limits[..., 0]
        self.hand_dof_upper_limits = joint_pos_limits[..., 1]

        # track goal resets
        self.reset_goal_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # used to compare object position
        self.in_hand_pos = self.object.data.default_root_pose.torch[:, 0:3].clone()
        self.in_hand_pos[:, 2] += 0.01
        
        # 텀블 축과 스텝당 각도
        self.target_angle = torch.full(
            (self.num_envs,), 2 * math.pi / self.cfg.rotation_steps, dtype=torch.float, device=self.device
        )
        
        # default goal positions and rotations
        self.goal_rot = torch.zeros((self.num_envs, 4), dtype=torch.float, device=self.device)
        self.goal_rot[:, 3] = 1.0  # Identity quaternion (XYZW)
        self.goal_pos = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.goal_pos[:, :] = torch.tensor([-0.2, -0.45, 0.68], device=self.device)
        
        # initialize goal marker
        self.goal_markers = VisualizationMarkers(self.cfg.goal_object_cfg)

        # track successe
        self.successes = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.consecutive_successes = torch.zeros(1, dtype=torch.float, device=self.device)

        self.override_default_joint_pos = torch.tensor([[0.000, 0.500, 0.000, 0.000, 
                                                        -0.750, 1.300, 0.000, 0.750, 
                                                         1.750, 1.500, 1.750, 1.750, 
                                                         0.000, 1.000, 0.000, 0.000]], device=self.device).repeat(self.num_envs, 1)

        self.object_pos = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.object_linvel = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.object_angvel = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.object_rot = torch.zeros((self.num_envs, 4), dtype=torch.float, device=self.device)
        self.object_rot[:, 3] = 1.0  # XYZW identity

        # initialize history tensor
        self.obs_hist_buf = torch.zeros((self.num_envs, self.cfg.observation_space // self.cfg.hist_len, self.cfg.hist_len), device=self.device, dtype=torch.double)            
        self.output_obs_hist_buf = torch.zeros(self.cfg.scene.num_envs, self.cfg.observation_space // self.cfg.hist_len, self.cfg.hist_len, device=self.cfg.sim.device, dtype=torch.double)
            
        # unit tensors
        self.x_unit_tensor = torch.tensor([1, 0, 0], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))
        self.y_unit_tensor = torch.tensor([0, 1, 0], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))
        self.z_unit_tensor = torch.tensor([0, 0, 1], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))

        # 목표 회전축 (월드 프레임 단위벡터)
        _axis_map = {"x": self.x_unit_tensor, "y": self.y_unit_tensor, "z": self.z_unit_tensor}
        if self.cfg.rotation_axis not in _axis_map:
            raise ValueError(f"rotation_axis must be one of {list(_axis_map)}, got {self.cfg.rotation_axis}")
        self.rot_axis = _axis_map[self.cfg.rotation_axis]

        # 진행량 보상을 위한 직전 스텝 회전 거리 버퍼
        self.prev_rot_dist = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        self.randomized_episode_lengths = torch.randint(int(self.cfg.min_episode_length_s / (self.cfg.sim.dt * self.cfg.decimation)), self.max_episode_length + 1, (self.num_envs,), dtype=torch.int32, device=self.device)

        # set adr up
        if self.cfg.enable_adr:
            self.leap_adr = LeapHandADR(self.event_manager, 
                                                    self.cfg.adr_cfg_dict, 
                                                    self.cfg.adr_custom_cfg_dict)
            self.step_since_last_dr_change = 0
            self.leap_adr.set_num_increments(self.cfg.starting_adr_increments)
            adr_utils.init_adr_obs_act_noise(self)

            self.obs_hist_buf = torch.zeros(self.num_envs, self.cfg.observation_space // self.cfg.hist_len, self.cfg.hist_len + self.cfg.obs_max_latency, device=cfg.sim.device, dtype=torch.float)
            self.obs_latency = torch.empty((self.num_envs, self.cfg.obs_per_timestep), device =self.cfg.sim.device)
            self.act_latency = torch.empty((self.num_envs, self.cfg.action_space), device =self.cfg.sim.device)
            self.act_hist_buf = torch.zeros(self.num_envs, self.cfg.action_space, self.cfg.act_max_latency + 1, device=self.cfg.sim.device, dtype=torch.float)

            print("starting ranges: ")
            print(self.leap_adr.print_params())
        
        # Initialize extras if not already present
        if not hasattr(self, "extras") or self.extras is None:
            self.extras = {}
        if "log" not in self.extras:
            self.extras["log"] = {}

        # bind write methods (Isaac Lab 3.0 indexed write API)
        self._set_joint_pos_target = self.hand.set_joint_position_target_index
        self._write_obj_root_pose = self.object.write_root_pose_to_sim_index
        self._write_obj_root_vel = self.object.write_root_velocity_to_sim_index
        self._write_hand_joint_pos = self.hand.write_joint_position_to_sim_index
        self._write_hand_joint_vel = self.hand.write_joint_velocity_to_sim_index

        self.sim_real_indices()

    def _setup_scene(self):
        # add hand, in-hand object, and goal object
        self.hand = Articulation(self.cfg.robot_cfg)
        self.object = RigidObject(self.cfg.object_cfg)
        # add ground plane
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        # clone and replicate (no need to filter for this environment)
        self.scene.clone_environments(copy_from_source=False)
        # add articulation to scene - we must register to scene to randomize with EventManager
        self.scene.articulations["robot"] = self.hand
        self.scene.rigid_objects["object"] = self.object
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone()

        if self.cfg.enable_adr:
            hand_noise = self.leap_adr.get_custom_param_value("robot_action_noise", "hand_noise")
            if hand_noise > 0:
                noise = torch.randn_like(actions) * hand_noise
                self.actions = actions + noise
            self.actions = obs_utils.create_action_latency(self, self.actions)

        self.actions = torch.clamp(self.actions, -1.0, 1.0)

    def _apply_action(self) -> None:

        if self.cfg.action_type=="relative":
            targets = self.prev_targets[:, self.actuated_dof_indices] + self.cfg.act_moving_average * self.actions
            self.cur_targets[:, self.actuated_dof_indices] = saturate(
                targets,
                self.hand_dof_lower_limits[:, self.actuated_dof_indices],
                self.hand_dof_upper_limits[:, self.actuated_dof_indices],
            )
        elif self.cfg.action_type=="absolute":
            self.cur_targets[:, self.actuated_dof_indices] = scale(
                self.actions,
                self.hand_dof_lower_limits[:, self.actuated_dof_indices],
                self.hand_dof_upper_limits[:, self.actuated_dof_indices],
            )
            self.cur_targets[:, self.actuated_dof_indices] = (
                self.cfg.act_moving_average * self.cur_targets[:, self.actuated_dof_indices]
                + (1.0 - self.cfg.act_moving_average) * self.prev_targets[:, self.actuated_dof_indices]
            )
            self.cur_targets[:, self.actuated_dof_indices] = saturate(
                self.cur_targets[:, self.actuated_dof_indices],
                self.hand_dof_lower_limits[:, self.actuated_dof_indices],
                self.hand_dof_upper_limits[:, self.actuated_dof_indices],
            )
        else:
            raise ValueError(f"Unsupported action type: {self.cfg.action_type}. Must be relative or absolute.")

        self.prev_targets[:, self.actuated_dof_indices] = self.cur_targets[:, self.actuated_dof_indices]

        if self.cfg.enable_adr:
            adr_utils.apply_object_wrench(self, self.object, "object")

        self._set_joint_pos_target(
            target=self.cur_targets[:, self.actuated_dof_indices], joint_ids=self.actuated_dof_indices
        )

    def _update_goal_rotation(self, goal_env_ids):
        # 설정된 축으로 한 스텝(2pi/rotation_steps) 전진
        add_rot = quat_from_angle_axis(self.target_angle, self.rot_axis)
        self.goal_rot[goal_env_ids] = quat_mul(add_rot[goal_env_ids], self.goal_rot[goal_env_ids])
        
        # update goal markers
        goal_pos = self.goal_pos + self.scene.env_origins
        self.goal_markers.visualize(goal_pos, self.goal_rot)

    def _get_observations(self) -> dict:
        frame = unscale(self.hand_dof_pos,
                    self.hand_dof_lower_limits,
                    self.hand_dof_upper_limits)  
        if self.cfg.store_cur_actions:
            frame = torch.cat((frame, self.cur_targets[:]), dim=-1)  

        self.obs_hist_buf[:, :, :-1] = self.obs_hist_buf[:, :, 1:]
        self.obs_hist_buf[:, :, -1] = frame    
        obs = self.obs_hist_buf.transpose(1, 2).reshape(self.num_envs, -1)   
        return {"policy": obs.float()}

    def _get_rewards(self) -> torch.Tensor:

        pose_diff_penalty = ((self.cur_targets[:, self.actuated_dof_indices] - self.override_default_joint_pos) ** 2).sum(-1)
        torque_penalty = (self.hand.data.computed_torque.torch ** 2).sum(-1)

        (
            total_reward,
            self.reset_goal_buf,
            self.successes[:],
            self.consecutive_successes[:],
            cur_rot_dist,
        ) = compute_tumble_rewards(
            self.reset_buf,
            self.reset_goal_buf,
            self.successes,
            self.consecutive_successes,
            self.prev_rot_dist,
            self.rot_axis,
            self.fingertip_pos,
            self.object_pos,
            self.object_rot,
            self.in_hand_pos,
            self.goal_rot,
            self.object_angvel,
            self.cfg.dist_reward_scale,
            self.cfg.progress_reward_scale,
            self.cfg.align_reward_scale,
            self.cfg.rot_eps,
            self.actions,
            self.cfg.action_penalty_scale,
            pose_diff_penalty,
            self.cfg.pose_diff_penalty_scale,
            self.cfg.pose_penalty_gate,
            torque_penalty,
            self.cfg.torque_penalty_scale,
            self.cfg.offaxis_penalty_scale,
            self.cfg.fingertip_penalty_scale,
            self.cfg.success_tolerance,
            self.cfg.success_angvel_tolerance,
            self.cfg.reach_goal_bonus,
            self.cfg.fall_dist,
            self.cfg.fall_penalty,
            self.cfg.av_factor,
        )
        # 다음 스텝의 진행량 계산용으로 저장
        self.prev_rot_dist[:] = cur_rot_dist

        self.extras["log"]["consecutive_successes"] = self.consecutive_successes.mean()
        self.extras["log"]["rot_dist"] = cur_rot_dist.mean()
        self.extras["log"]["pose_diff_penalty"] = pose_diff_penalty.mean() 
        self.extras["log"]["torque_info"] = torque_penalty.mean() 
        self.extras["log"]['object_linvel'] = torch.norm(self.object_linvel, p=1, dim=-1).mean()
        self.extras["log"]['roll'] = self.object_angvel[:, 0].mean()
        self.extras["log"]['pitch'] = self.object_angvel[:, 1].mean()
        self.extras["log"]['yaw'] = self.object_angvel[:, 2].mean()

        # Log episode length statistics
        self.extras["log"]["avg_episode_length_s"] = (self.randomized_episode_lengths.float() * self.cfg.sim.dt * self.cfg.decimation).mean()
        self.extras["log"]["min_episode_length_s"] = (self.randomized_episode_lengths.float() * self.cfg.sim.dt * self.cfg.decimation).min()
        self.extras["log"]["max_episode_length_s"] = (self.randomized_episode_lengths.float() * self.cfg.sim.dt * self.cfg.decimation).max()

        if self.cfg.enable_adr:
            adr_criteria = (self.consecutive_successes / (self.randomized_episode_lengths.float().mean() * self.cfg.sim.dt * self.cfg.decimation)).float().mean()
            self.extras["log"]["adr_criteria"] = adr_criteria

        # update goal if the goal has been reached
        goal_env_ids = self.reset_goal_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(goal_env_ids) > 0:
            self._update_goal_rotation(goal_env_ids)
            self.reset_goal_buf[goal_env_ids] = 0
            # 목표가 점프했으므로 새 목표 기준으로 다시 계산.
            # 이 줄이 없으면 성공할 때마다 -(스텝각) * progress_scale 만큼 큰 벌점을 맞는다.
            self.prev_rot_dist[goal_env_ids] = rotation_distance(
                self.object_rot[goal_env_ids], self.goal_rot[goal_env_ids]
            )

        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_intermediate_values()
        # reset when cube has fallen
        goal_dist = torch.norm(self.object_pos - self.in_hand_pos, p=2, dim=-1)
        out_of_reach = goal_dist >= self.cfg.fall_dist
        time_out = self.episode_length_buf >= self.randomized_episode_lengths - 1

        # NOTE: 원본(z축 스핀)에는 여기에 flip 종료 조건이 있었다.
        #   flipped = |dot(obj_z, goal_z)| < 0.5  ->  out_of_reach |= flipped
        # 텀블은 뒤집는 것이 목적이므로 이 조건을 제거했다.
        # 대신 목표 축을 벗어난 회전은 compute_tumble_rewards 의 offaxis 페널티가 억제한다.

        return out_of_reach, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)

        if self.cfg.enable_adr:
            adr_criteria = (self.consecutive_successes.float().mean() / (self.randomized_episode_lengths.float().mean() * self.cfg.sim.dt * self.cfg.decimation)).float().mean()

        # resets articulation and rigid body attributes
        super()._reset_idx(env_ids)

        self.randomized_episode_lengths[env_ids] = torch.randint(
            int(self.cfg.min_episode_length_s / (self.cfg.sim.dt * self.cfg.decimation)), 
            self.max_episode_length + 1, 
            (len(env_ids),), 
            dtype=torch.int32, 
            device=self.device
        )

        # reset object
        object_default_pose = self.object.data.default_root_pose.torch.clone()[env_ids]
        object_default_vel = torch.zeros_like(self.object.data.default_root_vel.torch[env_ids])
        dof_pos = self.override_default_joint_pos[env_ids] 
        dof_vel = self.hand.data.default_joint_vel.torch[env_ids] 
        
        object_default_pose[:, 0:3] += self.scene.env_origins[env_ids]

        if self.cfg.enable_adr:
            x_width = self.leap_adr.get_custom_param_value("object_spawn", "x_width_spawn")
            y_width = self.leap_adr.get_custom_param_value("object_spawn", "y_width_spawn")
            x_rot = self.leap_adr.get_custom_param_value("object_spawn", "x_rotation")
            y_rot = self.leap_adr.get_custom_param_value("object_spawn", "y_rotation")
            z_rot = self.leap_adr.get_custom_param_value("object_spawn", "z_rotation")
            
            # Apply randomization
            if x_width > 0 or y_width > 0:
                pos_noise = sample_uniform(-1.0, 1.0, (len(env_ids), 2), device=self.device)
                object_default_pose[:, 0] += pos_noise[:, 0] * x_width
                object_default_pose[:, 1] += pos_noise[:, 1] * y_width
            
            if x_rot > 0:
                x_rot_noise = sample_uniform(-1.0, 1.0, (len(env_ids),), device=self.device)
                x_rot_quat = quat_from_angle_axis(x_rot_noise * x_rot, self.x_unit_tensor[env_ids])
                object_default_pose[:, 3:7] = quat_mul(x_rot_quat, object_default_pose[:, 3:7])
                
            if y_rot > 0:
                y_rot_noise = sample_uniform(-1.0, 1.0, (len(env_ids),), device=self.device)
                y_rot_quat = quat_from_angle_axis(y_rot_noise * y_rot, self.y_unit_tensor[env_ids])
                object_default_pose[:, 3:7] = quat_mul(y_rot_quat, object_default_pose[:, 3:7])
                
            if z_rot > 0:
                z_rot_noise = sample_uniform(-1.0, 1.0, (len(env_ids),), device=self.device)
                z_rot_quat = quat_from_angle_axis(z_rot_noise * z_rot, self.z_unit_tensor[env_ids])
                object_default_pose[:, 3:7] = quat_mul(z_rot_quat, object_default_pose[:, 3:7])

            joint_pos_noise_width = self.leap_adr.get_custom_param_value("robot_spawn", "joint_pos_noise")
            joint_vel_noise_width = self.leap_adr.get_custom_param_value("robot_spawn", "joint_vel_noise")

            if joint_pos_noise_width > 0:
                joint_pos_noise = sample_uniform(-1.0, 1.0, (len(env_ids), self.num_hand_dofs), device=self.device)
                dof_pos += joint_pos_noise * joint_pos_noise_width
                
            if joint_vel_noise_width > 0:
                joint_vel_noise = sample_uniform(-1.0, 1.0, (len(env_ids), self.num_hand_dofs), device=self.device)
                dof_vel += joint_vel_noise * joint_vel_noise_width

        self._write_obj_root_pose(root_pose=object_default_pose, env_ids=env_ids)
        self._write_obj_root_vel(root_velocity=object_default_vel, env_ids=env_ids)

        # reset hand
        self.prev_targets[env_ids] = dof_pos
        self.cur_targets[env_ids] = dof_pos
        self.hand_dof_targets[env_ids] = dof_pos
        self.successes[env_ids] = 0

        self._set_joint_pos_target(target=dof_pos, env_ids=env_ids)
        self._write_hand_joint_pos(position=dof_pos, env_ids=env_ids)
        self._write_hand_joint_vel(velocity=dof_vel, env_ids=env_ids)

        if self.cfg.enable_adr and len(env_ids) > 0:
            adr_utils.update_adr_obs_act_noise(self, env_ids)

            obs_latency_resets =  self.leap_adr.get_custom_param_value("obs_latency","latency") - torch.randint(0, self.cfg.obs_latency_rand + 1, (len(env_ids),1), device=self.cfg.sim.device)
            obs_latency_resets = torch.maximum(obs_latency_resets, torch.tensor(0))
            self.obs_latency[env_ids, :] = obs_latency_resets.expand(-1, self.cfg.obs_per_timestep)
            
            act_latency_resets = self.leap_adr.get_custom_param_value("action_latency","hand_latency") - torch.randint(0, self.cfg.act_latency_rand + 1, (len(env_ids), 1), device=self.cfg.sim.device)
            act_latency_resets = torch.maximum(act_latency_resets, torch.tensor(0))
            self.act_latency[env_ids, :] = act_latency_resets.expand(-1, self.cfg.action_space)
            
            self.extras["log"]["num_adr_increases"] = self.leap_adr.num_increments()
            
            if self.step_since_last_dr_change >= self.cfg.min_steps_for_dr_change and\
                (adr_criteria >= self.cfg.min_tumble_adr_coeff):
                self.step_since_last_dr_change = 0
                self.leap_adr.increase_ranges()
                self.leap_adr.print_params()
                self.consecutive_successes.fill_(0.0)
            else:
                self.step_since_last_dr_change += 1

            # update whether to apply wrench for the episode
            self.object_mass = self.object.data.body_mass.torch.to(device=self.device) 
            self.apply_wrench = torch.where(
                torch.rand(self.num_envs, device=self.device) <= self.cfg.wrench_prob_per_rollout,
                True,
                False)

        # 목표 자세 초기화: 큐브의 현재 자세를 그대로 목표로 잡고 한 스텝 전진.
        # 원본은 roll/pitch 를 0 으로 깎아 목표를 항상 수평으로 유지했지만,
        # 텀블은 큐브가 임의의 면으로 놓인 상태에서 시작해 굴려야 하므로
        # 현재 자세를 그대로 기준으로 삼는다.
        self._compute_intermediate_values()
        self.goal_rot[env_ids] = self.object_rot[env_ids].clone()
        self._update_goal_rotation(env_ids)

        # 진행량 보상 버퍼 초기화 (새 목표 기준)
        self.prev_rot_dist[env_ids] = rotation_distance(
            self.object_rot[env_ids], self.goal_rot[env_ids]
        )

    def _compute_intermediate_values(self):
        # data for hand
        self.fingertip_pos = self.hand.data.body_pos_w.torch[:, self.finger_bodies]
        self.fingertip_rot = self.hand.data.body_quat_w.torch[:, self.finger_bodies]
        self.fingertip_pos -= self.scene.env_origins.repeat((1, self.num_fingertips)).reshape(
            self.num_envs, self.num_fingertips, 3
        )
        self.fingertip_velocities = self.hand.data.body_vel_w.torch[:, self.finger_bodies]

        self.hand_dof_pos = self.hand.data.joint_pos.torch
        self.hand_dof_vel = self.hand.data.joint_vel.torch 

        # data for object
        self.object_pos = self.object.data.root_pos_w.torch - self.scene.env_origins
        self.object_rot = self.object.data.root_quat_w.torch  # x,y,z,w (Isaac Lab 3.0)
        self.object_velocities = self.object.data.root_vel_w.torch
        self.object_linvel = self.object.data.root_lin_vel_w.torch
        self.object_angvel = self.object.data.root_ang_vel_w.torch 
            
    def sim_real_indices(self):
        sim2real_idx_16, _ = self.hand.find_joints(self.cfg.actuated_joint_names, preserve_order=True)
        sim2real_idx_16 = torch.tensor(sim2real_idx_16) - min(sim2real_idx_16)
        real2sim_idx_16 = torch.empty_like(sim2real_idx_16)
        real2sim_idx_16[sim2real_idx_16] = torch.arange(len(sim2real_idx_16))

        print(f"sim2real_indices: {sim2real_idx_16}")
        print(f"real2sim_indices: {real2sim_idx_16}")
            
@torch.jit.script
def scale(x, lower, upper):
    return 0.5 * (x + 1.0) * (upper - lower) + lower


@torch.jit.script
def unscale(x, lower, upper):
    return (2.0 * x - upper - lower) / (upper - lower)


@torch.jit.script
def rotation_distance(object_rot, target_rot):
    # Orientation alignment for the cube in hand and goal cube
    quat_diff = quat_mul(object_rot, quat_conjugate(target_rot))
    return 2.0 * torch.asin(torch.clamp(torch.norm(quat_diff[:, 0:3], p=2, dim=-1), max=1.0))  # XYZW: vector part is [0:3]

@torch.jit.script
def compute_tumble_rewards(
    reset_buf: torch.Tensor,
    reset_goal_buf: torch.Tensor,
    successes: torch.Tensor,
    consecutive_successes: torch.Tensor,
    prev_rot_dist: torch.Tensor,
    rot_axis: torch.Tensor,
    fingertip_pos: torch.Tensor,
    object_pos: torch.Tensor,
    object_rot: torch.Tensor,
    target_pos: torch.Tensor,
    target_rot: torch.Tensor,
    object_angvel: torch.Tensor,
    dist_reward_scale: float,
    progress_reward_scale: float,
    align_reward_scale: float,
    rot_eps: float,
    actions: torch.Tensor,
    action_penalty_scale: float,
    pose_diff_penalty: torch.Tensor,
    pose_diff_penalty_scale: float,
    pose_penalty_gate: float,
    torque_penalty: torch.Tensor,
    torque_penalty_scale: float,
    offaxis_penalty_scale: float,
    fingertip_penalty_scale: float,
    success_tolerance: float,
    success_angvel_tolerance: float,
    reach_goal_bonus: float,
    fall_dist: float,
    fall_penalty: float,
    av_factor: float,
):
    goal_dist = torch.norm(object_pos - target_pos, p=2, dim=-1)
    rot_dist = rotation_distance(object_rot, target_rot)

    # 1) 손 안 위치 유지 (기존과 동일)
    dist_rew = goal_dist * dist_reward_scale

    # 2) 진행량 보상 -- 기존 1/(theta+eps) 를 대체하는 주 신호.
    #    90도 목표에서는 1/(theta+eps) 가 초반에 0.6 밖에 안 나와 기울기가 죽는다.
    #    potential-based shaping 이므로 최적 정책을 바꾸지 않는다.
    progress_rew = (prev_rot_dist - rot_dist) * progress_reward_scale

    # 3) 근접 정렬 -- 마지막 다듬기용. 기존 rot_rew 와 같은 형태지만 비중이 작다.
    align_rew = 1.0 / (torch.abs(rot_dist) + rot_eps) * align_reward_scale

    # 4) 축 이탈 페널티 -- 원본의 flip 종료 조건을 대체한다.
    omega_par = (object_angvel * rot_axis).sum(-1, keepdim=True) * rot_axis
    omega_perp = torch.norm(object_angvel - omega_par, p=2, dim=-1)
    offaxis_pen = omega_perp * offaxis_penalty_scale

    # 5) 손끝 접촉 유지 -- 원본에서 계산만 하고 쓰이지 않던 항을 되살렸다.
    ft_dist = torch.norm(fingertip_pos - object_pos.unsqueeze(1), p=2, dim=-1).mean(-1)
    ft_pen = ft_dist * fingertip_penalty_scale

    # 6) 자세 정규화 -- 목표 근처에서만 적용해 텀블 중 재파지를 허용한다.
    near_goal = (torch.abs(rot_dist) < pose_penalty_gate).float()
    pose_pen = pose_diff_penalty * pose_diff_penalty_scale * near_goal

    action_penalty = torch.sum(actions**2, dim=-1)

    reward = (
        dist_rew
        + progress_rew
        + align_rew
        + offaxis_pen
        + ft_pen
        + pose_pen
        + action_penalty * action_penalty_scale
        + torque_penalty * torque_penalty_scale
    )

    # 7) 성공 판정 -- 자세 + 위치 + "멈춰 있을 것".
    #    각속도 조건이 없으면 큐브를 튕겨 목표를 지나가는 순간 보너스를 챙기고 떨어뜨릴 수 있다.
    ang_speed = torch.norm(object_angvel, p=2, dim=-1)
    goal_resets = torch.where(
        (torch.abs(rot_dist) <= success_tolerance)
        & (goal_dist <= 0.025)
        & (ang_speed <= success_angvel_tolerance),
        torch.ones_like(reset_goal_buf),
        reset_goal_buf,
    )
    successes = successes + goal_resets
    reward = torch.where(goal_resets == 1, reward + reach_goal_bonus, reward)

    # NOTE: 원본에는 여기에 yaw 각속도 대역 보너스(+1)가 있었다.
    #   (object_angvel[:, 2] > 0.25) & (< 1.5) -> reward + 1
    # 텀블은 연속 회전이 아니라 90도 단위 기동이므로 제거했다.

    # 8) 낙하
    reward = torch.where(goal_dist >= fall_dist, reward + fall_penalty, reward)
    resets = torch.where(goal_dist >= fall_dist, torch.ones_like(reset_buf), reset_buf)

    num_resets = torch.sum(resets)
    finished_cons_successes = torch.sum(successes * resets.float())
    cons_successes = torch.where(
        num_resets > 0,
        av_factor * finished_cons_successes / num_resets + (1.0 - av_factor) * consecutive_successes,
        consecutive_successes,
    )

    return reward, goal_resets, successes, cons_successes, rot_dist
