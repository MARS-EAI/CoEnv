"""
实时机器臂控制 - 双Franka传递圆筒任务
2x Franka机械臂配置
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
import threading
import queue


class DualFrankaPassCylinderController:
    def __init__(self):
        self.command_queue = queue.Queue()
        self.running = True

        print("="*70)
        print("双Franka传递圆筒 - 实时控制系统")
        print("="*70)
        print("配置: 2x Franka (panda-0 在右, panda-1 在左)")
        print("物体: 1x 圆筒 (cylinder)")
        print("="*70)

        # 创建环境
        self.env = gym.make(
            "DualFranka-rf",
            num_envs=1,
            obs_mode="state",
            control_mode="pd_joint_pos",
            render_mode="human",
            config="configs/table/dual_franka_pass_cylinder.yaml",
        )

        obs, info = self.env.reset(seed=0)
        print("✓ 环境创建成功！")

        # 获取所有机器人
        self.agents = self.env.unwrapped.agent.agents
        self.franka_0 = self.agents[0]  # panda-0
        self.franka_1 = self.agents[1]  # panda-1

        # 夹爪状态
        self.gripper_states = [1.0, 1.0]  # 两个Franka的夹爪状态

        # 获取机器人基座位置
        base_poses = [
            self.agents[0].robot.pose,
            self.agents[1].robot.pose
        ]

        # 初始化 Motion Planner
        print("\n初始化 Dual Franka Motion Planner...")
        self.solver = PandaArmMotionPlanningSolver_OpenLoop(
            env=self.env,
            debug=False,
            vis=True,
            base_pose=base_poses,
            visualize_target_grasp_pose=True,
            print_env_info=False,
            is_multi_agent=True,
        )
        self.solver.gripper_state = self.gripper_states
        print("✓ Motion Planner 初始化完成")

        # 获取物体信息
        self.cylinder = None
        if hasattr(self.env.unwrapped.scene_builder, 'movable_objects'):
            for obj_name, obj in self.env.unwrapped.scene_builder.movable_objects.items():
                if 'cylinder' in obj_name.lower():
                    self.cylinder = obj
                    break

        self.print_help()

    def print_help(self):
        print("\n" + "="*70)
        print("实时控制指令")
        print("="*70)
        print("\n【任务目标】")
        print("  将圆筒从一个机械臂传递给另一个机械臂")
        print("  - cylinder 初始位置约 [0.56, 0.64, 0.07]")
        print("\n【机械臂位置】")
        print("  - Franka-0 (panda-0): 右侧 [0.41, 0]")
        print("  - Franka-1 (panda-1): 左侧 [-0.41, 0]")
        print("\n【控制指令】(id: 0 或 1, 或 'both')")
        print("  franka <id> push <dx> <dy>        - 水平移动")
        print("  franka <id> lift <dz>             - 向上移动")
        print("  franka <id> descend <dz>          - 向下移动")
        print("  franka <id> move <dx> <dy> <dz>   - 3D移动")
        print("  franka <id> rotate <yaw> [pitch] [roll] - 旋转（度）")
        print("  franka <id> grasp <width>         - 夹爪 (-1闭, 1开)")
        print("  franka <id> release               - 打开夹爪")
        print("  franka both <command> <args>      - 同时控制两个")
        print("\n【系统指令】")
        print("  help / ?                          - 显示帮助")
        print("  status                            - 显示状态")
        print("  quit / exit                       - 退出")
        print("\n【示例动作序列 - 传递圆筒】")
        print("  # Franka-0 抓取圆筒")
        print("  franka 0 move 0.15 0.64 0.2       # 移到圆筒上方")
        print("  franka 0 descend 0.12             # 下降")
        print("  franka 0 grasp -0.8               # 夹紧")
        print("  franka 0 lift 0.15                # 抬起")
        print("  franka 0 push -0.3 0              # 移向中间")
        print("  # Franka-1 接收")
        print("  franka 1 move 0.3 0.3 0.3         # 移到交接位置")
        print("  franka 1 grasp -0.8               # 准备夹取")
        print("  franka 0 release                  # Franka-0 释放")
        print("  franka 1 lift 0.1                 # Franka-1 抬起")
        print("="*70)

    def print_status(self):
        """显示当前状态"""
        print("\n" + "="*70)
        print("当前状态")
        print("="*70)

        # Franka状态
        for i in range(2):
            pose = self.solver.env_agent[i].tcp.pose
            pos = pose.p[0].cpu().numpy()
            print(f"  Franka-{i} (panda-{i}):")
            print(f"    TCP位置: [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]")
            print(f"    夹爪状态: {self.gripper_states[i]:.2f}")

        # 圆筒状态
        if self.cylinder is not None:
            cyl_pos = self.cylinder.pose.p[0].cpu().numpy()
            print(f"  Cylinder:")
            print(f"    位置: [{cyl_pos[0]:.3f}, {cyl_pos[1]:.3f}, {cyl_pos[2]:.3f}]")

        print("="*70)

    def input_thread(self):
        """独立线程处理用户输入"""
        while self.running:
            try:
                cmd = input("\n>>> ")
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
                    cmd_start = 2
                else:
                    try:
                        robot_ids = [int(parts[1])]
                        if robot_ids[0] not in [0, 1]:
                            print("❌ id 必须是 0, 1 或 'both'")
                            return
                        cmd_start = 2
                    except ValueError:
                        print("❌ id 必须是 0, 1 或 'both'")
                        return

                action = parts[cmd_start]

                if action == 'push' and len(parts) >= cmd_start + 3:
                    dx, dy = float(parts[cmd_start + 1]), float(parts[cmd_start + 2])
                    print(f"→ Franka-{robot_ids} 水平移动: [{dx:.3f}, {dy:.3f}]")
                    result = self.solver.PUSH(delta_x=dx, delta_y=dy, agent_id=robot_ids)
                    if result == -1:
                        print("❌ 规划失败！尝试减小距离或换个方向")

                elif action == 'lift' and len(parts) >= cmd_start + 2:
                    dz = float(parts[cmd_start + 1])
                    print(f"→ Franka-{robot_ids} 向上: {dz:.3f}m")
                    result = self.solver.LIFT(delta_z=dz, agent_id=robot_ids)
                    if result == -1:
                        print("❌ 规划失败！尝试减小距离")

                elif action == 'descend' and len(parts) >= cmd_start + 2:
                    dz = float(parts[cmd_start + 1])
                    print(f"→ Franka-{robot_ids} 向下: {dz:.3f}m")
                    result = self.solver.DESCEND(delta_z=dz, agent_id=robot_ids)
                    if result == -1:
                        print("❌ 规划失败！尝试减小距离")

                elif action == 'move' and len(parts) >= cmd_start + 4:
                    dx, dy, dz = [float(parts[cmd_start + i]) for i in range(1, 4)]
                    print(f"→ Franka-{robot_ids} 3D移动: [{dx:.3f}, {dy:.3f}, {dz:.3f}]")
                    result = self.solver.MOVE(delta_x=dx, delta_y=dy, delta_z=dz, agent_id=robot_ids)
                    if result == -1:
                        print("❌ 规划失败！尝试减小距离或分步移动")

                elif action == 'rotate' and len(parts) >= cmd_start + 2:
                    # 支持 1-3 个参数：yaw [pitch] [roll]
                    angles = []
                    for i in range(1, min(4, len(parts) - cmd_start)):
                        try:
                            angles.append(float(parts[cmd_start + i]))
                        except (ValueError, IndexError):
                            break

                    if len(angles) == 0:
                        print("❌ 需要至少一个角度参数")
                        return

                    delta_yaw = np.deg2rad(angles[0]) if len(angles) >= 1 else 0
                    delta_pitch = np.deg2rad(angles[1]) if len(angles) >= 2 else 0
                    delta_roll = np.deg2rad(angles[2]) if len(angles) >= 3 else 0

                    print(f"→ Franka-{robot_ids} 旋转: yaw={angles[0]:.2f}°", end="")
                    if len(angles) >= 2:
                        print(f", pitch={angles[1]:.2f}°", end="")
                    if len(angles) >= 3:
                        print(f", roll={angles[2]:.2f}°", end="")
                    print()

                    result = self.solver.ROTATE(
                        delta_yaw=delta_yaw,
                        delta_pitch=delta_pitch,
                        delta_roll=delta_roll,
                        agent_id=robot_ids
                    )
                    if result == -1:
                        print("❌ 规划失败！")

                elif action == 'grasp' and len(parts) >= cmd_start + 2:
                    width = float(parts[cmd_start + 1])
                    print(f"→ Franka-{robot_ids} 夹爪: {width:.2f}")
                    self.solver.GRASP(target_width=width, agent_id=robot_ids)

                elif action == 'release':
                    print(f"→ Franka-{robot_ids} 打开夹爪")
                    self.solver.RELEASE(agent_id=robot_ids)

                else:
                    print(f"❌ 未知操作或参数不足: {action}")
                    print("   支持: push, lift, descend, move, rotate, grasp, release")

            else:
                print(f"❌ 未知命令: {parts[0]}")
                print("   输入 'help' 查看帮助")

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
                for id in range(2):
                    qpos = self.solver.robot[id].get_qpos()[0, :-2].cpu().numpy()
                    action = np.hstack([qpos, self.gripper_states[id]])
                    action_dict[f"panda-{id}"] = action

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
    print("\n双Franka传递圆筒 - 实时控制")
    print("="*70)
    controller = DualFrankaPassCylinderController()
    controller.run()
