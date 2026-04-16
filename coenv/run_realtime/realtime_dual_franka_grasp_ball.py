"""
实时机器臂控制 - 双 Franka 抓球任务
2x Franka 机器人配置
支持通过命令行实时发送指令控制机器臂
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gymnasium as gym
import numpy as np
import sapien
from tasks import *
from planner.motionplanner_openloop import PandaArmMotionPlanningSolver_OpenLoop
from transforms3d.euler import quat2euler, euler2quat
import threading
import queue


class MultiRobotEnvWrapper:
    """环境包装器，让单独的solver能在多机器人环境中工作"""
    def __init__(self, real_env, robot_prefix, robot_index, all_robots_info, gripper_states_ref):
        self.real_env = real_env
        self.robot_prefix = robot_prefix
        self.robot_index = robot_index
        self.all_robots_info = all_robots_info
        self.gripper_states_ref = gripper_states_ref
        self._unwrapped = real_env.unwrapped

    @property
    def unwrapped(self):
        return self._unwrapped

    def step(self, action):
        full_action_dict = {}

        # 添加当前solver的动作
        if isinstance(action, dict):
            for key, val in action.items():
                full_action_dict[key] = val
        else:
            key = f"{self.robot_prefix}-{self.robot_index}"
            full_action_dict[key] = action

        # 补充其他机器人的动作（保持位置）
        for name, (robot, gripper_idx, gripper_states) in self.all_robots_info.items():
            if name not in full_action_dict:
                qpos = robot.get_qpos()[0, :-2].cpu().numpy()
                gripper_val = gripper_states[gripper_idx]
                full_action = np.hstack([qpos, gripper_val])
                full_action_dict[name] = full_action

        return self.real_env.step(full_action_dict)

    def render_human(self):
        return self.real_env.render_human()


class DualFrankaGraspBallController:
    def __init__(self):
        self.command_queue = queue.Queue()
        self.running = True

        print("="*70)
        print("🤖 双 Franka 抓球任务 - 实时控制系统")
        print("="*70)
        print("配置: 2x Franka (左右对称)")
        print("="*70)

        # 创建环境
        self.env = gym.make(
            "DualFranka-rf",
            num_envs=1,
            obs_mode="state",
            control_mode="pd_joint_pos",
            render_mode="human",
            config="configs/table/dual_franka_grasp_ball.yaml",
        )

        obs, info = self.env.reset(seed=0)
        print("✓ 环境创建成功！")

        # 获取两个 Franka 机器人
        self.agents = self.env.unwrapped.agent.agents
        self.franka_0 = self.agents[0]
        self.franka_1 = self.agents[1]

        # 夹爪状态 - 每个机器人独立的列表
        self.franka_0_gripper_states = [1.0]
        self.franka_1_gripper_states = [1.0]

        # 机器人信息字典
        self.all_robots_info = {
            "panda-0": (self.franka_0.robot, 0, self.franka_0_gripper_states),
            "panda-1": (self.franka_1.robot, 0, self.franka_1_gripper_states),
        }

        # 获取机器人基座位置
        franka_0_base_pose = self.franka_0.robot.pose
        franka_1_base_pose = self.franka_1.robot.pose

        print(f"\n机器人基座位置:")
        print(f"  Franka-0: p={franka_0_base_pose.p[0].cpu().numpy()}")
        print(f"  Franka-1: p={franka_1_base_pose.p[0].cpu().numpy()}")

        # 初始化 Franka-0 Planner
        print("\n初始化 Franka-0 Motion Planner...")
        franka_0_env_wrapper = MultiRobotEnvWrapper(
            real_env=self.env,
            robot_prefix="panda",
            robot_index=0,
            all_robots_info=self.all_robots_info,
            gripper_states_ref=self.franka_0_gripper_states
        )
        franka_0_env_wrapper._unwrapped = type('obj', (object,), {
            'agent': self.franka_0,
            'scene': self.env.unwrapped.scene,
            'control_timestep': self.env.unwrapped.control_timestep,
            'render_human': self.env.unwrapped.render_human
        })()

        self.franka_0_solver = PandaArmMotionPlanningSolver_OpenLoop(
            env=franka_0_env_wrapper,
            debug=False,
            vis=True,
            base_pose=franka_0_base_pose,
            visualize_target_grasp_pose=True,
            print_env_info=False,
            is_multi_agent=False,
        )
        self.franka_0_solver.gripper_state = self.franka_0_gripper_states
        print("✓ Franka-0 Planner 完成")

        # 初始化 Franka-1 Planner
        print("\n初始化 Franka-1 Motion Planner...")
        franka_1_env_wrapper = MultiRobotEnvWrapper(
            real_env=self.env,
            robot_prefix="panda",
            robot_index=1,
            all_robots_info=self.all_robots_info,
            gripper_states_ref=self.franka_1_gripper_states
        )
        franka_1_env_wrapper._unwrapped = type('obj', (object,), {
            'agent': self.franka_1,
            'scene': self.env.unwrapped.scene,
            'control_timestep': self.env.unwrapped.control_timestep,
            'render_human': self.env.unwrapped.render_human
        })()

        self.franka_1_solver = PandaArmMotionPlanningSolver_OpenLoop(
            env=franka_1_env_wrapper,
            debug=False,
            vis=True,
            base_pose=franka_1_base_pose,
            visualize_target_grasp_pose=False,  # 关闭可视化避免名称冲突
            print_env_info=False,
            is_multi_agent=False,
        )
        self.franka_1_solver.gripper_state = self.franka_1_gripper_states
        print("✓ Franka-1 Planner 完成")

        # 获取球的位置
        try:
            ball = self.env.unwrapped.ball
            ball_pos = ball.pose.p[0].cpu().numpy()
            print(f"\n球的位置: [{ball_pos[0]:.3f}, {ball_pos[1]:.3f}, {ball_pos[2]:.3f}]")
        except:
            print("\n警告: 无法获取球的位置")

        self.print_help()

    def print_help(self):
        print("\n" + "="*70)
        print("🎮 实时控制指令")
        print("="*70)
        print("\n【Franka 控制】(robot_id: 0 或 1, 或 'both')")
        print("  franka <id> push <dx> <dy>        - 水平移动")
        print("  franka <id> lift <dz>             - 向上移动")
        print("  franka <id> descend <dz>          - 向下移动")
        print("  franka <id> move <dx> <dy> <dz>   - 3D移动")
        print("  franka <id> rotate <yaw> [pitch] [roll]  - 旋转（度）")
        print("  franka <id> grasp <width>         - 夹爪 (-0.7闭, 1开)")
        print("  franka <id> release               - 打开夹爪")
        print("  franka both <command> <args>      - 同时控制两个机器人")
        print("\n【系统指令】")
        print("  help / ?                          - 显示帮助")
        print("  status                            - 显示状态")
        print("  quit / exit                       - 退出")
        print("\n【示例动作序列】")
        print("  # Franka-0 抓球")
        print("  franka 0 push 0.1 0               # 向前移动")
        print("  franka 0 descend 0.1              # 下降")
        print("  franka 0 grasp -0.7               # 夹紧")
        print("  franka 0 lift 0.15                # 抬起")
        print("  # 两个机器人同时操作")
        print("  franka both lift 0.1              # 同时抬起")
        print("  franka both grasp -0.7            # 同时夹紧")
        print("="*70)

    def print_status(self):
        """显示当前状态"""
        print("\n" + "="*70)
        print("📊 当前状态")
        print("="*70)

        # Franka-0 状态
        pose_0 = self.franka_0.tcp.pose
        pos_0 = pose_0.p[0].cpu().numpy()
        quat_0 = pose_0.q[0].cpu().numpy()
        euler_0 = quat2euler(quat_0, 'sxyz')
        euler_deg_0 = np.rad2deg(euler_0)

        print(f"  Franka-0:")
        print(f"    位置: [{pos_0[0]:.3f}, {pos_0[1]:.3f}, {pos_0[2]:.3f}]")
        print(f"    姿态 (roll, pitch, yaw): [{euler_deg_0[0]:.1f}°, {euler_deg_0[1]:.1f}°, {euler_deg_0[2]:.1f}°]")
        print(f"    夹爪: {self.franka_0_gripper_states[0]:.2f}")

        # Franka-1 状态
        pose_1 = self.franka_1.tcp.pose
        pos_1 = pose_1.p[0].cpu().numpy()
        quat_1 = pose_1.q[0].cpu().numpy()
        euler_1 = quat2euler(quat_1, 'sxyz')
        euler_deg_1 = np.rad2deg(euler_1)

        print(f"  Franka-1:")
        print(f"    位置: [{pos_1[0]:.3f}, {pos_1[1]:.3f}, {pos_1[2]:.3f}]")
        print(f"    姿态 (roll, pitch, yaw): [{euler_deg_1[0]:.1f}°, {euler_deg_1[1]:.1f}°, {euler_deg_1[2]:.1f}°]")
        print(f"    夹爪: {self.franka_1_gripper_states[0]:.2f}")

        # 球的位置和距离
        try:
            ball = self.env.unwrapped.ball
            ball_pos = ball.pose.p[0].cpu().numpy()
            print(f"\n  球的位置: [{ball_pos[0]:.3f}, {ball_pos[1]:.3f}, {ball_pos[2]:.3f}]")

            dist_0 = np.linalg.norm(pos_0 - ball_pos)
            dist_1 = np.linalg.norm(pos_1 - ball_pos)
            print(f"  距离:")
            print(f"    Franka-0 到球: {dist_0:.3f}m")
            print(f"    Franka-1 到球: {dist_1:.3f}m")
        except:
            pass

        print("="*70)

    def input_thread(self):
        """独立线程处理用户输入"""
        while self.running:
            try:
                cmd = input("\n🤖 >>> ")
                if cmd.strip():
                    self.command_queue.put(cmd.strip())
            except (EOFError, KeyboardInterrupt):
                self.running = False
                break

    def parse_and_execute_command(self, cmd):
        """解析并执行命令"""
        parts = cmd.lower().split()
        if not parts:
            return

        try:
            # 系统指令
            if parts[0] in ['quit', 'exit', 'q']:
                self.running = False
                return

            if parts[0] in ['help', '?']:
                self.print_help()
                return

            if parts[0] == 'status':
                self.print_status()
                return

            # Franka 控制
            if parts[0] == 'franka':
                if len(parts) < 3:
                    print("❌ 格式: franka <id|both> <command> [args]")
                    return

                if parts[1] == 'both':
                    robot_ids = [0, 1]
                    solvers = [self.franka_0_solver, self.franka_1_solver]
                    cmd_start = 2
                else:
                    try:
                        robot_id = int(parts[1])
                        if robot_id not in [0, 1]:
                            print("❌ id 必须是 0, 1 或 'both'")
                            return
                        robot_ids = [robot_id]
                        solvers = [self.franka_0_solver if robot_id == 0 else self.franka_1_solver]
                        cmd_start = 2
                    except ValueError:
                        print("❌ id 必须是 0, 1 或 'both'")
                        return

                action = parts[cmd_start]

                if action == 'push' and len(parts) >= cmd_start + 3:
                    dx, dy = float(parts[cmd_start + 1]), float(parts[cmd_start + 2])
                    print(f"→ Franka-{robot_ids} 水平移动: [{dx:.3f}, {dy:.3f}]")
                    for solver in solvers:
                        result = solver.PUSH(delta_x=dx, delta_y=dy, agent_id=0)
                        if result == -1:
                            print("❌ 规划失败！")

                elif action == 'lift' and len(parts) >= cmd_start + 2:
                    dz = float(parts[cmd_start + 1])
                    print(f"→ Franka-{robot_ids} 向上: {dz:.3f}m")
                    for solver in solvers:
                        result = solver.LIFT(delta_z=dz, agent_id=0)
                        if result == -1:
                            print("❌ 规划失败！")

                elif action == 'descend' and len(parts) >= cmd_start + 2:
                    dz = float(parts[cmd_start + 1])
                    print(f"→ Franka-{robot_ids} 向下: {dz:.3f}m")
                    for solver in solvers:
                        result = solver.DESCEND(delta_z=dz, agent_id=0)
                        if result == -1:
                            print("❌ 规划失败！")

                elif action == 'move' and len(parts) >= cmd_start + 4:
                    dx, dy, dz = [float(parts[cmd_start + i]) for i in range(1, 4)]
                    print(f"→ Franka-{robot_ids} 3D移动: [{dx:.3f}, {dy:.3f}, {dz:.3f}]")
                    for solver in solvers:
                        result = solver.MOVE(delta_x=dx, delta_y=dy, delta_z=dz, agent_id=0)
                        if result == -1:
                            print("❌ 规划失败！")

                elif action == 'rotate' and len(parts) >= cmd_start + 2:
                    # 支持1-3个参数: yaw [pitch] [roll]
                    yaw_deg = float(parts[cmd_start + 1])
                    pitch_deg = float(parts[cmd_start + 2]) if len(parts) >= cmd_start + 3 else 0.0
                    roll_deg = float(parts[cmd_start + 3]) if len(parts) >= cmd_start + 4 else 0.0

                    yaw_rad = np.deg2rad(yaw_deg)
                    pitch_rad = np.deg2rad(pitch_deg)
                    roll_rad = np.deg2rad(roll_deg)

                    print(f"→ Franka-{robot_ids} 旋转 (yaw, pitch, roll): ({yaw_deg:.1f}°, {pitch_deg:.1f}°, {roll_deg:.1f}°)")
                    for solver in solvers:
                        result = solver.ROTATE(delta_yaw=yaw_rad, delta_pitch=pitch_rad, delta_roll=roll_rad, agent_id=0)
                        if result == -1:
                            print("❌ 规划失败！")

                elif action == 'grasp' and len(parts) >= cmd_start + 2:
                    width = float(parts[cmd_start + 1])
                    print(f"→ Franka-{robot_ids} 夹爪: {width:.2f}")
                    for solver in solvers:
                        solver.GRASP(target_width=width, agent_id=0)

                elif action == 'release':
                    print(f"→ Franka-{robot_ids} 打开夹爪")
                    for solver in solvers:
                        solver.RELEASE(agent_id=0)

                else:
                    print(f"❌ 未知操作或参数不足")

            else:
                print(f"❌ 未知机器人: {parts[0]}")
                print("   支持: franka")

        except Exception as e:
            print(f"❌ 执行出错: {e}")
            import traceback
            traceback.print_exc()

    def run(self):
        """主循环"""
        input_thread = threading.Thread(target=self.input_thread, daemon=True)
        input_thread.start()

        print("\n✓ 实时控制系统已启动！")
        print("  输入 'help' 查看指令列表")
        print("  输入 'status' 查看机械臂状态")

        try:
            while self.running:
                # 处理指令
                try:
                    cmd = self.command_queue.get(timeout=0.01)
                    self.parse_and_execute_command(cmd)
                except queue.Empty:
                    pass

                # 保持位置并渲染
                action_dict = {}

                qpos_0 = self.franka_0_solver.robot[0].get_qpos()[0, :-2].cpu().numpy()
                action_0 = np.hstack([qpos_0, self.franka_0_gripper_states[0]])
                action_dict["panda-0"] = action_0

                qpos_1 = self.franka_1_solver.robot[0].get_qpos()[0, :-2].cpu().numpy()
                action_1 = np.hstack([qpos_1, self.franka_1_gripper_states[0]])
                action_dict["panda-1"] = action_1

                try:
                    obs, reward, terminated, truncated, info = self.env.step(action_dict)
                    self.env.render_human()
                except AttributeError:
                    pass

        except KeyboardInterrupt:
            print("\n\n⚠ 用户中断")

        finally:
            print("\n正在关闭...")
            self.env.close()
            print("✓ 完成！")


if __name__ == "__main__":
    print("\n🤖 双 Franka 抓球任务 - 实时控制")
    print("="*70)
    controller = DualFrankaGraspBallController()
    controller.run()
