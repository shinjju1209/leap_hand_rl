# Isaac Lab 3.0 이식 + y축 텀블 태스크

`leap-hand/LEAP_Hand_Isaac_Lab` 을 Isaac Lab 3.0 / Isaac Sim 6.0.1 로 이식하고,
90도 텀블 태스크를 추가한 저장소.

## 1. 이식 (Isaac Lab 2.2 → 3.0)

pretrained 체크포인트를 **재학습 없이 그대로** 사용하도록 이식했다.
검증: observation 96 / action 16 유지, 900스텝 헤드리스 실행에서 NaN 0, 리셋 0회,
mean_reward 42.68, GUI 렌더링 정상.

주요 breaking change 와 대응:

| 항목 | 2.x | 3.0 |
|---|---|---|
| Quaternion | WXYZ | **XYZW** — identity `(1,0,0,0)` → `(0,0,0,1)` |
| `rotation_distance` 벡터부 | `quat_diff[:, 1:4]` | **`quat_diff[:, 0:3]`** |
| 데이터 접근 | `data.joint_pos` | `data.joint_pos.torch` (ProxyArray) |
| 쓰기 API | `set_joint_position_target(...)` | `set_joint_position_target_index(target=...)` — **키워드 전용** |
| joint limits | `root_physx_view.get_dof_limits()` | `data.joint_limits.torch` |
| root state | `data.default_root_state` | `data.default_root_pose.torch` / `default_root_vel.torch` |
| mass | `root_physx_view.get_masses()` | `data.body_mass.torch` |
| PhysX cfg | `isaaclab.sim.PhysxCfg`, `physx=` | `isaaclab_physx.physics.PhysxCfg`, **`physics=`** |
| `configclass` | `from isaaclab.utils import configclass` | **`from isaaclab.utils.configclass import configclass`** (동명 모듈에 가려짐) |
| `randomize_actuator_gains` | `operation` 생략 가능 | **`operation` 필수** (`"abs"` 가 2.x 기본값) |
| `_ALL_INDICES` | 존재 | **삭제됨** → `torch.arange(num_envs)` |
| GUI 실행 | `--headless` 없으면 GUI | **기본 헤드리스**, GUI 는 `--viz kit` 필요 |

`scripts/rl_games/{train,play}.py` 는 공식 3.0 스크립트로 교체하고 PLACEHOLDER 에
`import LEAP_Isaaclab.tasks` 한 줄만 추가했다. 공식 `train_rl_games.py` 는
`scripts/reinforcement_learning/common.py` 에 의존해 단독 실행이 안 되므로
자체 완결형인 `train.py` 쪽을 사용한다.

## 2. 텀블 태스크 (`Isaac-Tumble-Cube-Leap`)

`source/LEAP_Isaaclab/LEAP_Isaaclab/tasks/leap_hand_tumble/`.
기존 `leap_hand_reorient` (z축 스핀) 는 수정하지 않았다. 관측/행동 차원 동일(96/16).

목표: 큐브를 **월드 y축** 기준 90도 굴려 윗면을 바꾼다.
z축 스핀 정책과 조합하면 주사위 6면 어디로든 평균 1회 텀블로 도달 가능.

### y축을 고른 근거 (실측)

파지 자세에서 손끝 위치를 재보면:

```
fingertip        x=-0.0650  y=-0.1291  z=+0.5563   검지
fingertip_2      x=-0.0146  y=-0.1469  z=+0.5444   중지
fingertip_3      x=+0.0379  y=-0.1434  z=+0.5572   약지
thumb_fingertip  x=-0.0452  y=-0.0463  z=+0.5722   엄지
cube center      x=-0.0035  y=-0.1029  z=+0.5718
```

세 손가락이 x축을 따라 폭 0.103m 로 나열되고 엄지가 -y 쪽에서 마주본다.
세 손가락은 x 에 수직인 y-z 평면에서 굴곡하므로 **x축 토크는 만들 수 없고**,
차등 굴곡으로 y축 토크를 낸다. `scripts/probe_axis.py` 로 재현 가능.

### 보상함수 변경점 (z축 스핀 대비)

| 항 | z축 스핀 | 텀블 | 이유 |
|---|---|---|---|
| 회전 주 신호 | `1/(θ+0.1)` | **`(θ_prev − θ) × 50`** | 90도에서 `1/(θ+0.1)` 은 0.6 에서 시작해 초반 기울기가 죽음. 진행량은 전 구간 균일 (potential-based shaping) |
| 근접 정렬 | 위와 동일 항 | 유지하되 보조 역할 | 마지막 다듬기용 |
| 자세 정규화 | `−0.3` 상시 | **`−0.1`, `|θ|<0.5` 일 때만** | 텀블 중 재파지를 막던 항 |
| 낙하 페널티 | `−10` | **`−50`** | 회전 성공률보다 유지율이 중요 |
| 낙하 임계 | `0.07 m` | **`0.09 m`** | 텀블 중 중심 이동 폭이 큼 |
| 성공 판정 | 자세+위치 | **+ `‖ω‖ ≤ 1.0`** | 튕겨 지나가며 보너스만 챙기는 것 방지 |
| 축 이탈 | (flip 종료) | **`−0.5 × ‖ω − (ω·ŷ)ŷ‖`** | 제거한 flip 종료를 대체 |
| 손끝 접촉 | 계산만, 미사용 | **`−1.0 × mean‖p_ft − p_obj‖`** | 원본의 죽은 코드를 되살림 |
| 안정 회전 보너스 | `+1` (yaw 대역) | **제거** | 연속 회전이 아니라 단위 기동 |
| flip 종료 | `|dot(obj_z,goal_z)|<0.5` | **제거** | 뒤집는 것이 목적인데 성공 시 에피소드가 끊김 |

**함정**: 목표가 90도 점프하면 θ 가 0 → 1.57 로 튀어 진행량 보상이 큰 음수가 된다.
목표 전진 직후와 에피소드 리셋 시 `prev_rot_dist` 를 새 목표 기준으로 재계산해야 한다.

### 미해결 (다음 작업)

1. **hold 단계 미구현.** 현재는 성공 즉시 목표가 전진하므로 정책이 (a) 모멘텀으로
   굴려서 90도 지점들을 통과하며 보너스만 수확하거나 (b) 정지·유지를 학습하지 않을
   위험이 있다. 데모는 "텀블 → 정지 → 카메라 판독" 이 필요하므로,
   성공 판정을 "각도 도달 후 45스텝(1.5초) 유지 완료" 로 바꿔야 한다.
2. **z 정책 정지 오버슈트 미측정.** 목표값을 얼렸을 때 큐브가 관성으로 몇 도 더
   도는지 모른다. 25도를 넘으면 텀블 시작 자세가 정렬을 벗어나 기하가 깨진다.
   측정 후 `object_spawn.z_rotation` 범위를 열어 텀블 정책이 흡수하게 할 계획.
3. **커리큘럼 미실행.** `rotation_steps` 12(30도) → 8 → 6 → 4(90도) 순으로
   단계별 `--max_iterations 400` 학습 권장. 90도부터 시작하면 랜덤 정책 성공률 0.

## 3. 환경 재구성 (다른 PC에서 이어서 작업할 때)

```bash
# 1) 공식 Isaac Lab 소스 (API 참조 + 베이스 이미지 빌드용)
git clone --branch v3.0.0-beta2.patch1 https://github.com/isaac-sim/IsaacLab.git

# 2) 베이스 이미지 빌드 (Isaac Sim 6.0.1)
cd IsaacLab
docker build -f docker/Dockerfile.base \
  --build-arg ISAACSIM_BASE_IMAGE_ARG=nvcr.io/nvidia/isaac-sim \
  --build-arg ISAACSIM_VERSION_ARG=6.0.1 \
  --build-arg ISAACSIM_ROOT_PATH_ARG=/isaac-sim \
  --build-arg ISAACLAB_PATH_ARG=/workspace/isaaclab \
  --build-arg DOCKER_USER_HOME_ARG=/root \
  -t isaac-lab:3.0.0-beta2-patch1-sim6.0.1 .

# 3) 이 저장소의 파생 이미지
cd <this repo>/docker
docker compose --env-file .env.base build     # -> leap-hand-isaaclab:sim6.0.1
```

베이스 이미지 digest: `nvcr.io/nvidia/isaac-sim:6.0.1@sha256:783444c706538aa76cf5126e911ddc5e618779e6105305ad4af4260362a30aa9`
내부 `/isaac-sim/VERSION` 은 `6.0.1-rc.7+release.42383` (GA 문자열은 아님).

## 4. 실행

```bash
REPO=/path/to/this/repo
CK=/workspace/isaaclab_extension_template/logs/rl_games/leap_hand_reorient/pretrained/nn/leap_hand_reorient.pth

# z축 스핀 정책 GUI 재생
docker run -d --gpus all --network host --name leap-hand-sim6 \
  -e DISPLAY=$DISPLAY -e OMNI_KIT_ALLOW_ROOT=1 -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v $REPO:/workspace/isaaclab_extension_template \
  -v leap-isaac-cache-kit:/isaac-sim/kit/cache \
  -v leap-isaac-cache-compute:/root/.nv/ComputeCache \
  --entrypoint bash leap-hand-isaaclab:sim6.0.1 -c \
  "cd /workspace/isaaclab_extension_template && /workspace/isaaclab/isaaclab.sh -p \
   scripts/rl_games/play.py --task Isaac-Reorient-Cube-Leap --num_envs 1 \
   --checkpoint $CK --real-time --viz kit \
   env.viewer.eye=[0.45,-0.45,0.85] env.viewer.lookat=[0.0,-0.08,0.56]"

# 텀블 태스크 스모크 테스트
... -p scripts/smoke_tumble.py --headless

# 텀블 학습 (커리큘럼 1단계)
... -p scripts/rl_games/train.py --task Isaac-Tumble-Cube-Leap --headless --max_iterations 400
```

GUI 는 반드시 `--viz kit` 이 필요하다 (3.0 부터 기본 헤드리스).
뷰어 카메라를 지정하지 않으면 기본값 `(7.5,7.5,7.5)` 에서 원점을 보므로
20cm 짜리 손이 화면에 안 보인다.

## 5. 데모 계획 (주사위 면 맞추기)

카메라는 **RL 루프 밖**에 둔다. 정책 관측은 고유수용성 96차원 그대로.

```
[웹캠 30Hz] 면당 ArUco -> (윗면 번호, yaw)
     -> [플래너] 목표까지 필요한 프리미티브 시퀀스
     -> [정책 30Hz] z축 스핀 정책 / y축 텀블 정책 스위칭
```

z 스핀은 윗면을 바꾸지 않고 옆면 4개를 순환시키므로, 텀블 축 하나만 있으면
6면 전부 도달 가능하다 (옆면 4개는 1회, 바닥면은 2회, 기댓값 1.0회).

주사위 출력 사양: **한 변 70mm, 무게 140g** (인필 25~30% 자이로이드, 벽 2줄,
모서리 챔퍼 ≤0.5mm, 면당 ArUco 50mm `DICT_4X4_50`).
학습 분포가 6.6~7.5cm / density 400 이므로 70mm·140g 이 분포 중앙에 온다.
일반 주사위(1.6cm)는 분포 밖이라 동작하지 않는다.
