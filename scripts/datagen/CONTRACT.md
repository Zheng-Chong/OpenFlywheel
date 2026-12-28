# G1-D 数据契约

本仓库生成仿真数据、在本仓库做仿真评估、在外部训练模型，三方共用这份约定。改其中任何一条，都要同时改代码、本文件和 `registry.json`，放在同一个提交里。

## 文件

**原始回合**（`scripts/datagen/collect.py` 写出）：一个回合对应一个 `episode_<布局号>.hdf5`，格式是 XPolicyLab 标准轨迹格式（XPolicyLab README「Trajectory Data Format」）；同目录下有一个同名的 `.json` 质检单。

| HDF5 键 | 内容 |
| :-- | :-- |
| `data_format_version` | `v1.0` |
| `instruction` | 评估环境给策略的那句指令（任务的 `gen_instruction`），录制时原样取 `obs["instruction"]` |
| `additional_info/` | `frequency`（30）、`env_cfg`、`physics_dt`、`layout`、`sim_backend`（必填，默认 `isaacsim`）、`sim_solver`（必填，如 `physx` / `mujoco_cpu` / `mujoco_warp` / `genesis_rigid`） |
| `state/left_arm_joint_states` 等 | (T, D) float32，取自评估时的 `obs["state"]` |
| `action/` | 与 `state/` 同名，取自发给 `take_action` 的动作 |
| `vision/cam_head/colors` 等 | 用 `encode_image_bit` 编码的 JPEG，存成定长字节列 |
| `vision/<cam>/depths` 等 | 当前 `collect.py`/`run_batch.py` 保留所有已渲染相机的深度，`--depth-cameras` 可指定子集，`--no-record-depth` 可关闭。2026-12-26 起原始 HDF5 以 **16-bit 无损 `FFV1`（`gray16le`，Matroska `.mkv`）1D `uint8` 视频字节流**保存 `uint16` 毫米深度（`0..65535 mm`，`0` 表示无效/超距；属性 `encoding="ffv1_mkv"`、`codec="ffv1"`、`pix_fmt="gray16le"`、`unit="mm"`、`depth_scale=0.001`、`frames=T`、`height=H`、`width=W`、`shape_thw=[T,H,W]`，体积较 HDF5-LZF 缩小 `~3.2×`、比特级 `0 mm` 无损）；通过 `scripts/datagen/depth_video.py` 的 `read_hdf5_depth_uint16` 读取，同时透明向后兼容历史 3D `uint16`（`mm`）与 `float32`（`m`）数组。相机内参 `(3,3)`、逐帧外参 `(T,4,4)` 及 USD 轴约定不变。旧任务包迁移保留其原来的相机、深度默认和训练特征。 |
| `affordance_2d/<cam>/`（可选） | 开启 `--record-affordance-2d`、`OFW_COLLECT_AFFORDANCE` 或 `observation.vision.affordance` 时写入：`object_bbox_xyxy_norm` `(T, 4)`、`affordance_bbox_xyxy_norm` `(T, 4)`、`keypoints_xy_score` `(T, K, 3)`、`selected_grasp_xy_norm` `(T, 2)`、`heatmap_uint8` `(T, H_hm, W_hm)`。这里的物体框和抓取点与 `annotations/` 的不是同一种，见下文「两种框、两种抓取点」 |
| `privileged/` | 我们自己加的扩展字段，只给审计用（例如豆子位置、杯子位姿），训练时不要读。录制器自己加的（2026-11-18 起）：`motion_manipulability_<臂键>`（每帧该臂末端 6×7 雅可比的可操作度 sqrt(det(J Jᵀ))，奇异位形时为 0）、`motion_grip_force_<夹爪>`（每帧两个指垫的接触合力，N，同 `obs["gripper_force"]`）。倒豆 Plus 专家 v7 起（插件 `g1d_pour_beans_plus_limited`；别的倒豆插件不记）加 `phase`（n×2 int8，[左, 右] 手当前所在专家步骤在 `scripts/g1d/cup_to_cup_phases.py` `C2C_PHASES` 里的序号，sidecar `phases` 是名称表），做子任务 / 技能标签的来源 |
| `tactile/`（可选，`--record-tactile`） | 灵巧手独立触觉观测，严格分流、**严禁将深度换算为牛顿力**：`tactile/physx_elastomer_force/{force_world_n,force_norm_n}`（10 路 PhysX 原生法向接触合力，单位 `N`，float32；后续新后端新增引擎中立别名 `tactile/contact_force/`，旧键保持向后兼容）与 `tactile/official_tacmap_depth/{depth_m,depth_uint8}`（10 路几何穿透深度，单位 `m` float32 与厂家 `vendor_uint8`，非光学 RGB/FEM） |
| `annotations/` | 只在 `collect.py --annotate [标签]` 时有（2026-11-26 起，`schema` = `ofw_annotations_v1`，见下文），可以给训练读；它借上面的深度开关拿深度判遮挡，但不写 `vision/<cam>/depths`（要深度图另加 `--record-depth`）；相机参数和深度共用 `vision/<cam>/intrinsic_matrix`、`extrinsic_matrices` |

**逐帧标注 `annotations/`**（`scripts/datagen/annotate.py`）：帧与 `state/`、`vision/` 一一对应（动作前的观测），T 为帧数；像素 `(u, v)` 向右、向下，左上像素中心 (0.5, 0.5)；世界是环境系，`collect.py` 只开一个环境，环境原点为 0，和 `vision/<cam>/extrinsic_matrices` 的世界相同。相机用 `vision/<cam>/` 下那两个矩阵：OpenCV 轴向（+z 向前、+y 向下）的世界←相机位姿 = 外参 × diag(1, -1, -1, 1)。只在原始 HDF5 里，不进 LeRobot 发布格式。

| 键 | 内容 |
| :-- | :-- |
| `hand/<left\|right>/grasp_point`、`quat_wxyz`、`jaw` | 每帧两指垫中点 (T,3)、手的朝向 (T,4)（x 轴沿手指、y 轴是夹爪闭合方向）、夹爪开度 (T,)（0 合 .. 1 开） |
| `<标签>/pose`、`surface_points_local` | 物体每帧位姿 (T,7)（x y z qw qx qy qz）；物体系下 2048 个表面采样点 |
| `<标签>/<相机>/bbox_visible`、`bbox_amodal` | (T,4) `u0 v0 u1 v1`：相机看得见的表面采样点的框（按深度图判遮挡，看不见为 NaN）；在相机前方的全部采样点的框（不论遮挡，可超出画面） |
| `<标签>/<相机>/visible_ratio` | (T,) 朝向相机且在相机前方的采样点里看得见的比例 |
| `<标签>/<相机>/point`、`point_visible` | (T,2) 抓取点在图像里的位置（在相机后方为 NaN）、(T,) 它周围 1.2 cm 内的表面采样点是否有看得见的 |
| `<标签>/grasp/found`、`arm`、`frame` | 最终把物体拿住的那次抓取：物体比开局高 2 cm 以上、某只手的两指垫中点在物体包围盒（外扩 3 cm）内且夹爪没有空合的帧里，最后一段连续帧的第一帧（试抬后松开或掉落再抓时记后一次）；没有为 `False`、`""`、`-1` |
| `<标签>/grasp/point_local`、`anchor_local`、`approach_local`、`closing_local`、`jaw` | 那一帧物体系下的两指垫中点、抓取点（手接近时最先碰到的表面点）、接近方向、闭合方向、夹爪开度；没有为 NaN |

质检单另有 `annotation`：`schema`、`labels`、`cameras`，每个标签的 `grasp`（`found`、`arm`、`frame`）、首帧各相机可见比例 `first_visible_ratio`、各相机抓取点可见的帧占比 `point_visible_share`。

**两种框、两种抓取点**：训练要物体框和抓取点时读 `annotations/`。

- 框：`annotations/<标签>/<相机>/bbox_visible`、`bbox_amodal` 是标准物体框：按渲染网格的表面采样点和深度图判遮挡算出，支持多个标签和每个录制的相机，不需要 `affordance.json`。`affordance_2d/<cam>/object_bbox_xyxy_norm` 是 `affordance.json` 里物体系 3D 包围盒 8 个角点的投影（归一化到 [0, 1]、裁到画面内，只有完全被挡住时才置空），只有一个目标，比物体本身偏大，只作热力图的参照。
- 抓取点：`annotations/<标签>/grasp/` 和 `<相机>/point` 是这个回合里手实际拿住物体的点，从手和物体的运动反推，任何专家采的回合都有。`affordance_2d/<cam>/selected_grasp_xy_norm` 是专家规划时选定的抓取点，只有 Sharpa Wave 插件（`g1d_{pick,place,handover}_anything_sharpa_wave`）提供，其余为 NaN（`has_selected_grasp` 为 false）。前者是结果、后者是计划，两者可以不同。

物体的尺寸和颜色泛化写在布局里（`scripts/g1d/build_asset.py` 的 `RANDOMIZE`，按任务和标签打开，现有任务都没开）：刚体条目的 `scale` 是等比缩放（质量已按体积换算，`physics.mass`），`visual.color` 是线性 RGB 纯色（`visual.color_parts` 只给列出的网格换色）。它们随 `additional_info/layout` 进每个回合，按回合统计泛化范围时读这里。

质检单字段：`accepted`、`acceptance_version`、`hold_frames`、`stable_frames`、`task_success`、`env_cfg`、`physics_dt`、`sim_backend`、`sim_solver`、`layout_seed`、`layout_id`、`layout_sha256`、`planned_poses`、`state_keys`、`joint_names`、`revision`、`expert`（专家版本：`task`、`version`、`plugin`、`commit`、`drift`，见 `scripts/datagen/experts.json`；没有登记版本时为 null），以及插件附加的字段。2026-11-18 起还有 `joint_limits`（每臂的软关节限位，rad）和 `motion`（运动合理性，`scripts/datagen/motion.py`）：每臂指令（从第一帧状态算起）和状态的峰值、99 分位关节速度，峰值加速度和加加速度，离关节限位的最小距离；每个夹爪指令每步的最大变化；每臂最小可操作度、每个夹爪的峰值指垫力；`violations` 列出超过真机限值（`scripted_demo.Limiter` 用的 0.8 rad/s、离限位 0.05 rad、夹爪每步变化）的项。加速度、加加速度、可操作度和力还没有实测的真机限值，只记录不判定。`motion` 不影响 `accepted`。

**发布格式**：LeRobot v3.0，由原生单次打开导出器 `scripts/datagen/_lerobot_exporter.py`（`export.py` 默认路径，`OFW_EXPORT_LEGACY=1` 可回退 `XPolicyLab/scripts/transform_lerobot_v30_format.py` + `patch_converter`）生成。键名：`observation.state`、`action`、`observation.images.cam_high`（对应 `cam_head`）、`observation.images.cam_left_wrist`、`observation.images.cam_right_wrist`（RGB 视频为 SVT-AV1 `preset=8`）；**2026-12-08 起新数据集强制附带 `observation.depth.<cam>`，2026-12-26 起升级为 16-bit 无损 `FFV1 gray16le` `.mkv` 视频流**（路径 `videos/observation.depth.<cam>/chunk-*/file-*.mkv`，`dtype="video"`, `shape=(1, H, W)`，`info={"video.codec": "ffv1", "video.pix_fmt": "gray16le", "unit": "mm", "depth_scale": 0.001, ...}`，比特级无损存储 `uint16` 毫米深度 `0..65535 mm`、`0` 表示无效/超距，体积较 16-bit PNG 再降 `~1.94×`、编码提速 `~4.3×`；训练/评测加载前调用 `ofw_data.open_lerobot_dataset(...)` 或 `ofw_data.install_lerobot_depth_video_patch()` 注入 PyAV/FFmpeg 16-bit 解码补丁，避免上游 `torchvision` 将 16-bit 灰度视频截断为 8-bit RGB24，读回 `(1, H, W)` `torch.int16` 后通过 `.view(np.uint16)` 或 `export.decode_lerobot_depth_uint16` 比特级还原；`verify()` 与 `pre_upload_check.py` 同时向后兼容历史 `dtype="image"` 16-bit PNG 深度数据集，历史无深度数据仅在显式传 `--allow-no-depth` 时允许导出/过检）；`robot_type` 是 `unified_robot`，电机名为 `left_joint_0..7`、`right_joint_0..7`。

## 观测与动作

- **16 维向量的顺序**：左臂 7 个关节、左夹爪、右臂 7 个关节、右夹爪。左右臂各自的关节顺序以质检单里的 `joint_names` 为准；G1-D 是 shoulder_pitch、shoulder_roll、shoulder_yaw、elbow、wrist_roll、wrist_pitch、wrist_yaw。关节角单位是 rad。
- **19 维固定底盘 Wholebody 向量（`g1d_wb19`，腰部升降 + 弯腰，不含底盘）**：使用开启 `observation.robot.body_states: true` 的固定底盘配置（`env_cfg/g1d_wb.yml`、`g1d_lab_wb.yml`、`g1d_shenzhen_lab_wb.yml`、`g1d_beans_rigid_wb.yml`、`g1d_lab_beans_rigid_wb.yml`、`g1d_shenzhen_lab_beans_rigid_wb.yml`）采集时，在 16 维之后依次追加 `waist_joint_state`（2 维 `[waist_yaw, waist_pitch]`，rad，对应官方 12 号电机 WaistYaw / `torso_Joint`、14 号电机 WaistPitch / `Yaw_Joint`；首期只采升降+弯腰时 `waist_yaw` 锁为 `0.0`）与 `lift_joint_state`（1 维 `lift_height`，m，范围 `[0.0, 0.42]`，两级 `LZ_mt_Joint`、`LZ_it_Joint` 等分行程），不含底盘 `base_velocity` / `base_pose`。录制器 `collect.py`、`motion.py`（腰部限速 `REAL_WAIST_VMAX = 0.5 rad/s`、升降限速 `REAL_LIFT_VMAX = 0.0765 m/s`）与 `export.py`（通过 `patch_converter_wb19` 在内存态扩展 `XPolicyLab` 转换器输出 19 维 `left_joint_0..7`、`right_joint_0..7`、`waist_yaw`、`waist_pitch`、`lift_height`）均自动识别 19 维并保持 16 维向后兼容。移动底盘任务 `g1d_deliver_cup_to_lounge`（`g1d_counter_mobile`）仍不在本契约采集范围内。
- **58/61 维 Sharpa Wave 灵巧手向量（`g1d_sharpa_wave` / `g1d_sharpa_wave_w01_se`）**：使用 `g1d_office_sharpa_wave` / `g1d_shenzhen_lab_sharpa_wave`（58 维 `[L7, L22, R7, R22]`，单位 rad，关节顺序同 `real2sim/robot/g1d_sharpa_wave/model_contract.json`）或开启 `body_states: true` 的 `*_sharpa_*_wb` 配置（61 维，追加 `waist_joint_state` 2 维 + `lift_joint_state` 1 维；亦支持单开腰或单开升降的 60/59 维）。质检单记录 `robot_model`（`"g1d_sharpa_wave"` 或 `"g1d_sharpa_wave_w01_se"`）、`state_dims`、`hand_joint_names`、可选 `grasp_type` 与可选 `tactile` 元数据；`export.py` 通过 `patch_converter` 与 `lerobot_feature_schema` 导出 58/61 维 LeRobot v3 schema（`left_joint_0..28`、`right_joint_0..28` 及可选 `waist_yaw`/`waist_pitch`/`lift_height`，并按 `robot_model` 禁止与 16 维 Dex1-1 混排）。开启 `--record-tactile` 时，10 路 PhysX `elastomer` 接触力（N）与 10 路 `official_tacmap_depth`（m / vendor_uint8）独立写入 HDF5 `tactile/`，互不混写、严禁深度换算为力。
- **66D state / 63D action 移动底盘全身 Sharpa Wave W01 SE 向量（`g1d_*_sharpa_w01_se_x_anything_mobile_wb`）**：在 `body_states: true` 基础上开启 `observation.robot.mobile_base_states: true` 时，`observation.state` 在 61 维之后依次追加 `base_velocity`（2 维 `[base_vx, base_vyaw]`，底盘坐标系 m/s、rad/s）与 `base_pose`（3 维 `[base_x, base_y, base_yaw]`，相对回合起点的里程计位姿 m、m、rad，第 0 帧恒为 `[0, 0, 0]`，不泄漏桌面世界坐标），总计 **66 维**；`action` 仅含可控量 `base_velocity`（不含只读 `base_pose`），总计 **63 维**（`left_joint_0..28`、`right_joint_0..28`、`waist_yaw`、`waist_pitch`、`lift_height`、`base_vx`、`base_vyaw`）。质检单同时记录 `state_keys`/`state_dims`（66D）与 `action_keys`/`action_dims`（63D）；`collect.py`、`motion.py`（检查底盘速度限值 `±1.5 m/s`、`±0.6 rad/s` 并记录移动路程）、`export.py`（非对称 LeRobot v3 schema 与转换补丁）、`audit.py`、`replay.py` 与 `twitch.py` 均原生支持非对称 66D/63D。
- **54/57 维 Wuji Hand 2.1 灵巧手向量（`g1d_wuji_hand2_1`）**：使用 `g1d_office_wuji_hand2_1` / `g1d_shenzhen_lab_wuji_hand2_1`（54 维 `[L7, L20, R7, R20]`，单位 rad，关节顺序同 `real2sim/robot/g1d_wuji_hand2_1/model_contract.json`）或开启 `body_states: true` 的 `g1d_{office,shenzhen_lab}_wuji_hand2_1_x_anything_wb` 配置（57 维，追加 `waist_joint_state` 2 维 + `lift_joint_state` 1 维，仅头部双目 `[cam_head, cam_head_right]`）。质检单记录 `robot_model`（`"g1d_wuji_hand2_1"`）、`state_dims`、`hand_joint_names`、可选 `grasp_type` 与可选 `tactile` 元数据；`export.py` 自动导出 54/57 维 LeRobot v3 schema（`left_joint_0..26`、`right_joint_0..26` 及可选 `waist_yaw`/`waist_pitch`/`lift_height`，并按 `robot_model` 禁止与 Dex1-1 或 Sharpa Wave 混排）。开启 `--record-tactile` 时，10 路 PhysX 指尖远节（`l/r_{thumb,index_finger,middle_finger,ring_finger,pinky}_distal`）法向接触力（N）独立写入 HDF5 `tactile/physx_elastomer_force/`。
- **夹爪 / 灵巧手 state**：两指夹爪为两指关节实测位置的均值，换算到 0（闭合）到 1（张开），被物体挡住时读数停在物体宽度对应的开度上、不裁剪；灵巧手（`ee_type: hand` / `dexhand`）为各主动手指关节实测弧度角（按 `gripper_joints_name` 顺序）。均由 env 配置里的 `observation.robot.ee_state: measured` 打开，G1-D 及灵巧手配置都已打开；不写这个键时仍是上一步的指令值，这是 RoboDojo 原来的行为，X5 等任务不受影响。
- **夹爪 action**：指令值，刻度同上，执行前裁剪到 [0, 1]。
- **夹持力**（不在数据里）：G1-D 的 obs 有 `obs["gripper_force"]["left_ee" / "right_ee"]`，是两个指垫（`*_dex1_finger_link_{1,2}_tip`）上 ContactSensor 读出的接触合力大小，单位 N，顺序同两个手指关节（挤压的法向力加上托住物体的摩擦力）。只有 `robot_config` 里写了 `FINGER_PADS` 的机器人才有这个键。录制器不写它，所以 16 维 state 不变；真机能否给出对应的量还没确认。
- **机械臂 action**：关节位置目标，30 Hz。仿真在每个动作内部做插值，与真机控制器的跟踪方式不同（见 README「控制对齐」）。
- **帧对齐**：第 t 帧的图像和 state 都是在执行 `action[t]` 之前采集的。
- **相机**：`cam_head` 是头部双目的左眼（640×480，fx ≈ 279.5）；`cam_left_wrist`、`cam_right_wrist` 是左、右腕相机（640×480，2026-12-02 起按真机 ChArUco 标定 `sq382j` 对齐为位姿 `[0.0715, 0, 0.0448]`、俯 30°、fx ≈ 298；此前历史数据为宇树名义合同位姿 `[0.0627, 0, 0.0555]`、fx ≈ 314）。都按针孔模型渲染，没有加畸变，腕部主点的偏移也没有建模。
- **深度与 2D Affordance 观测（`obs["vision"][<cam>]`）**：2026-12-08 起 G1-D 相机配置（`env_cfg/camera/g1d*_camera.yml`）与全部采集 `env_cfg/*.yml` 默认开启 `observation.vision.depth: true` 与 `distance_to_image_plane`，`ObsManager` 在 `obs["vision"][<cam>]` 注入 `depth`（`(H, W)` float32，单位 m）；`collect.py`/`run_batch.py` 默认记录全相机深度至 HDF5（`--no-record-depth` 可显式关闭；`run_batch.py --resume` 继承旧批次的 `record_depth` 设置）。2D Affordance 仍默认关闭，开启 `observation.vision.affordance` / `OFW_COLLECT_AFFORDANCE` 时，基于物体实时位姿与 `affordance.json`（结合 `depth` 做遮挡与前景裁切）注入 `obs["vision"][<cam>]["affordance"]`（含 `heatmap`、`heatmap_uint8`、`object_bbox_xyxy_norm`、`affordance_bbox_xyxy_norm`、`keypoints` 等）。`collect.py` 可直接消费 `obs["vision"]` 的 `depth` 与 `affordance`，或在未预计算时从 3D 回退投影。

### CAD 生成的 Aurora Lite / G1-WS 变体

`g1d_aurora_lite_ws` 使用完整 G1-D 基体和双侧 Aurora Lite，不能套用上面的 Dex1 真机 0–5.4 映射。归一化 action/state 仍为 0 闭合、1 全开；主指 `q=0..0.0425 m`，另一指相反轴等行程，实际开度为两指行程之和（0–85 mm）。手臂 14 维加两个夹爪标量仍为 16 维；腰和升降不进此向量。

此变体只有 `cam_head` 和 `cam_head_right` 两路头部 RGB，没有 `cam_left_wrist` / `cam_right_wrist` RGB。另提供四路 WS 仿真观测：Simple/FEM RGB、深度、Marker 和节点力，厂家 Python3.10 进程单向生成，不能当作真实传感器标定。2026-10-24 增加独立 `g1d_four_pad_episode.v1` 试验数据链路与完整拾取/搬运/放置验证：240Hz物理、10Hz录制，无损HDF5与官方LeRobot0.4.4 Dataset API的四触觉视频导出。它不走本节原有三RGB的XPolicyLab转换器，不是已有30Hz基准发布格式；现有策略不能直接认定兼容。详见 `scripts/g1d/xense_gripper/DATA_PIPELINE.md`。腕端安装/TCP、当前机器人零位、手眼、部件惯量及真实材料响应仍待实测。

## 仿真配置

- 每个回合都把 env 配置名写在 `additional_info/env_cfg`、质检单和数据集卡片里。**用这份数据训练出的策略，评估时必须用同一个 env 配置**。XPolicyLab 的 checkpoint 目录名里带 `env_cfg_type`，配置用错时会找不到 checkpoint。
- 物理步长：`g1d`、`g1d_counter`、`g1d_lab`、`g1d_school`、`g1d_shenzhen_lab` 是 1/300 s；`g1d_beans_collect`（办公室）和 `g1d_shenzhen_lab_beans_collect`（深圳实验室，布局和结果目录同 `g1d_shenzhen_lab`）是 1/600 s，专门给颗粒任务用。颗粒任务不要在 1/300 s 下评估：每步最大位移 8.3 mm，已经超过“豆径 + 杯底厚”的 7.6 mm（判据见 `env_cfg/sim/g1d_beans_collect_sim.yml` 的注释）。
  - 红豆是 5.6 mm、0.1 g 的 PBD 颗粒（`scripts/g1d/build_asset.py` 的 `RED_BEAN_PHYSICS`）。摩擦 2026-11-01 起是 0.3（按真机 G1D-PourBeansEps380 的倒豆标定，见 `real2sim/ASSETS.md`），此前的数据集（办公室 2 份、深圳 500 条、倒半杯 r1）都是 0.2；布局里的 `Fluid` 条目写着各自用的值。倒半杯的高杯从 11-01 起按真机装满（约 3100 颗、131 mm），r1 数据是约 850 颗。
  - 刚体豆子（`granular`）的 env 配置（`g1d_beans_rigid_collect`、`g1d_shenzhen_lab_beans_rigid_collect`、`g1d_lab_beans_rigid_collect`、`g1d_lab_beans_eps380_rigid`，sim `env_cfg/sim/g1d_beans_rigid_sim.yml`）从 2026-11-10 起 PhysX `gpu_max_num_partitions` 是 32（此前默认 8），并开启 `enable_ccd: true`、`enable_external_forces_every_iteration: true`、`min_velocity_iteration_count: 2`；同时 `GranularObject`（速度迭代 2、开启 `enableSpeculativeCCD`）与 `RigidObject`（对带 `cavity` 的容器清掉子节点残留质量属性、设 `maxDepenetrationVelocity=5.0` 与 32/2 迭代 + `enableSpeculativeCCD`、将动态 `sdf` 转为高精度 `convexDecomposition`、对 `< 2.8 mm` 的超薄凸包壁分片在内存中向外加厚）根治了 SDF 夹紧炸豆和薄壁穿豆。之前在 8 分区、无上述刚体与 CCD 加固下采的数据集（倒豆子 Plus 各份、倒半杯刚体），评估旧模型或回放旧数据时与当前配置的豆子物理不完全一致。
  - 2026-10-19 用 `replay.py` 实测：在 `g1d_beans_collect` 下重放两条录制的量杯回合，机械臂 state 的最大偏差 ≤ 1e-4 rad；同一组动作放到 `g1d` 下，两条各洒出 57–59 颗豆子（约 9%），连任务自身的判据都不通过。
- 场景外观和桌高也属于环境：布局 Room 里的 `appearance_choice`（地板、墙面、桌面材质 id 和 `table_top_z`）和 `table_height` 随布局进回合记录。换了材质或桌高的数据，评估时要用同样设置生成的布局（`scripts/scenes/appearance.py`，见 `real2sim/scenes/SKILL.md`「换材质和升降桌」）。
- **仿真后端是一级环境维度**：所有新采回合在 HDF5 `additional_info/` 和质检单 JSON 中必须写入 `sim_backend`（`isaacsim` / `isaaclab_newton` / `mujoco` / `genesis`）和 `sim_solver`（`physx` / `mujoco_warp` / `steel` / `mujoco_cpu` / `genesis_rigid`）；可通过 `--sim-backend`、`OFW_SIM_BACKEND`（兼容 `ROBODOJO_SIM_BACKEND`）选择。历史未标注条目默认视为 `isaacsim` / `physx`。不同后端的接触、摩擦和求解器不同，评测榜单与基准成绩按 `sim_backend` 分桶隔离，禁止静默混比。
- 环境是否一致，用 `replay.py` 检查：把录下的动作在目标 env 配置里原样重放，对比 state 偏差和验收结果。
- 颗粒仿真不是逐位可复现的：同一配置、同一组动作，上面两条回放里有一条最后剩 1 颗豆子在源杯，没通过 100% 的严格验收（另一条通过）。判断环境是否一致，要看 state 偏差和豆子计数；严格判据本身的方差，要靠同一布局重复评估来估计。

## 布局划分

- `run_batch.py` 会在采集用的 seed 目录里写入 `split.json`（`"split": "train"`）。评估客户端遇到这种目录会直接拒绝，除非加 `--allow_train_layouts`；这个参数只给采集和回放用。
- 评估用的是没有 train 标记的 seed 目录。每份数据集用了哪些布局，记在 `registry.json` 里。

## 两种成功

- **评估成功**：任务自身的 `run_reward`。例如量杯任务的判据是：源杯回正时，至少 60% 的豆子离开源杯，其中至少 90% 进了目标杯。`_result.json` 里的 `success_rate` 就是按它算的。
- **数据验收**：插件定义的严格判据，版本号写在质检单的 `acceptance_version`。例如 `all_beans_retained_v2`：100% 的豆子进目标杯，两只杯子都在 30° 以内回正，并保持 30 帧。录制期间任务判据有没有触发过，记在质检单的 `task_success` 字段。

## 对应真机（sim2real 之前必须逐项核对）

- **夹爪**：真机遥操记录里，夹爪读数 0 是全闭、5.4 是全开，除以 5.4 就换到本契约的刻度。这个读数和指尖行程是否成线性，还没有标定过。
- **腕部相机**：`cam_left_wrist` 永远指左手相机。真机图像服务的 `left_wrist_camera` 流实际是右手相机，部署客户端默认设了 `SWAP_WRISTS=True`；2026-09-21 之前录的真机数据，左右是反的。
- **腰部关节**：官方 `g1_d.urdf`（v4 照搬）里关节名和转轴对不上：`torso_Joint` 绕 z 轴，是腰偏航（12 号电机 WaistYaw，±155°）；`Yaw_Joint` 绕 y 轴，是腰俯仰（14 号电机 WaistPitch，-2.5° 到 135°）。`waist_joint_state` 按电机顺序 [偏航, 俯仰]；回放真机全身状态时按电机号映射，不要按关节名。2026-12-07 起仿真默认按宇树官方 URDF + SDK2 / `unitree_sim_isaaclab` 拆分为 `waist_yaw`（`effort=30 N·m, kp=80, kd=3`）与 `waist_pitch`（`effort=80 N·m, kp=500, kd=12`，`rt/waistpitchcmd`），保持整机 `disable_gravity=True`。
- **升降柱和底盘**：真机走 `AgvClient`，升降是速度指令 `HeightAdjust`（满速 `76.5 mm/s`，实机 SysID `0.077 m/s`，高度从 `rt/hispeed_state` 读，官方示例 20 Hz PD 把目标高度换成速度），底盘是 `Move(vx, 0, vyaw)`（限幅 `±1.5 m/s`、`±0.6 rad/s`）。2026-12-07 起仿真默认启用宇树真机辨识响应（`env/robot_manager/robot_class/g1d_sysid.py`，源 `unitree_sim_isaaclab` `G1D_SYSID`）：底盘线速度 `delay=0.14 s, gain=1.0, accel=0.35 m/s², decel=1.2 m/s², tau=0.02 s`，角速度 `delay=0.10 s, gain=0.97, accel=1.8 rad/s², decel=4.0 rad/s², tau=0.02 s`，受阻超前上限 `(0.02 m, 0.05 rad)`；升降柱由控制器按 `0.077 m/s` 限速（超前 `0.01 m` 防顶死）并采用宇树稳定求解增益（`kp=1e5, kd=1e3, effort=5000 N, vel=1.0 m/s`）。回放旧数据或需要理想瞬时响应时，可在机器人 YAML 设 `body_sysid: false` 或设置环境变量 `OFW_G1D_SYSID=0`（兼容 `UNITREE_SIM_ALIGN=0`）。仿真的 `lift_joint_state` 仍为位置目标，部署端照官方示例换成速度；真机高度读数的零点和仿真的 0（升降柱最低）是否一致，还没核对。
- **头部图像**：真机是 1280×480 的左右拼接图（SBS），取左半边对应 `cam_head`。是裁剪还是缩放得到的，还没确认。

## 旧数据

`registry.json` 里标为 legacy 的数据集，是在这份契约之前导出的（2026-10-19 的 100 条量杯数据）。和本契约相比：
- 头部图像键叫 `cam_head`，不是 `cam_high`；`robot_type` 和电机名也不同。
- 指令是一句自定义的话，和评估时给策略的指令不同。
- 夹爪 state 同样是实测值。

用这份旧数据训练的策略，评估前要先把这几处对齐。
