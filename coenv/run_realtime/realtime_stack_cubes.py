"""
实时机器臂控制 - 双Franka堆叠方块任务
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


class DualFrankaStackCubesController:
    def __init__(self):
        self.command_queue = queue.Queue()
        self.running = True

        print("="*70)
        print("双Franka堆叠方块 - 实时控制系统")
        print("="*70)
        print("配置: 2x Franka (panda-0 在右, panda-1 在左)")
        print("物体: 2x 方块 (红色cubeA在右, 蓝色cubeB在左)")
        print("="*70)

        # 创建环境
        self.env = gym.make(
            "DualFranka-rf",
            num_envs=1,
            obs_mode="state",
            control_mode="pd_joint_pos",
            render_mode="human",
            config="configs/table/dual_franka_stack_cubes.yaml",
        )

        obs, info = self.env.reset(seed=0)
        print("✓ 环境创建成功！")

        # 获取所有机器人
        self.agents = self.env.unwrapped.agent.agents
        self.franka_0 = self.agents[0]  # panda-0 (右侧)
        self.franka_1 = self.agents[1]  # panda-1 (左侧)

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
        self.cubeA = None  # 红色方块 (右侧)
        self.cubeB = None  # 蓝色方块 (左侧)
        if hasattr(self.env.unwrapped.scene_builder, 'movable_objects'):
            for obj_name, obj in self.env.unwrapped.scene_builder.movable_objects.items():
                if 'cubeA' in obj_name.lower():
                    self.cubeA = obj
                elif 'cubeB' in obj_name.lower():
                    self.cubeB = obj

        self.print_help()

    def print_help(self):
        print("\n" + "="*70)
        print("实时控制指令")
        print("="*70)
        print("\n【任务目标】")
        print("  将两个方块移动到桌子中央并堆叠起来")
        print("  - cubeA (红色): 初始位置约 [0.45, 0.45, 0.025]")
        print("  - cubeB (蓝色): 初始位置约 [-0.45, 0.45, 0.025]")
        print("  - 目标: 在中央位置 [0, 0.45] 堆叠")
        print("\n【机械臂位置】")
        print("  - Franka-0 (panda-0): 右侧 [0.41, 0] - 负责红色方块")
        print("  - Franka-1 (panda-1): 左侧 [-0.41, 0] - 负责蓝色方块")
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
        print("\n【示例动作序列 - 堆叠方块】")
        print("  # 策略1: Franka-1先将蓝色方块移到中央作为底座")
        print("  franka 1 move -0.05 0.45 0.2      # 移到蓝色方块上方")
        print("  franka 1 rotate 0 -90             # 垂直向下")
        print("  franka 1 descend 0.15             # 下降到抓取高度")
        print("  franka 1 grasp -0.6               # 夹紧")
        print("  franka 1 lift 0.15                # 抬起")
        print("  franka 1 move 0.45 0 0            # 移向中央")
        print("  franka 1 descend 0.12             # 放下")
        print("  franka 1 release                  # 释放")
        print("  franka 1 lift 0.1                 # 抬起")
        print("  # Franka-0将红色方块堆叠到蓝色方块上")
        print("  franka 0 move 0.05 0.45 0.2       # 移到红色方块上方")
        print("  franka 0 rotate 0 -90             # 垂直向下")
        print("  franka 0 descend 0.15             # 下降")
        print("  franka 0 grasp -0.6               # 夹紧")
        print("  franka 0 lift 0.15                # 抬起")
        print("  franka 0 move -0.45 0 0.05        # 移到中央上方")
        print("  franka 0 descend 0.08             # 轻轻放下")
        print("  franka 0 release                  # 释放")
        print("  franka 0 lift 0.1                 # 抬起")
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
            quat = pose.q[0].cpu().numpy()
            print(f"  Franka-{i} (panda-{i}):")
            print(f"    TCP位置: [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]")
            print(f"    夹爪状态: {self.gripper_states[i]:.2f}")

        # 方块状态
        if self.cubeA is not None:
            cubeA_pos = self.cubeA.pose.p[0].cpu().numpy()
            print(f"  CubeA (红色):")
            print(f"    位置: [{cubeA_pos[0]:.3f}, {cubeA_pos[1]:.3f}, {cubeA_pos[2]:.3f}]")

        if self.cubeB is not None:
            cubeB_pos = self.cubeB.pose.p[0].cpu().numpy()
            print(f"  CubeB (蓝色):")
            print(f"    位置: [{cubeB_pos[0]:.3f}, {cubeB_pos[1]:.3f}, {cubeB_pos[2]:.3f}]")

        # 检查堆叠状态
        if self.cubeA is not None and self.cubeB is not None:
            cubeA_pos = self.cubeA.pose.p[0].cpu().numpy()
            cubeB_pos = self.cubeB.pose.p[0].cpu().numpy()
            xy_dist = np.sqrt((cubeA_pos[0] - cubeB_pos[0])**2 + (cubeA_pos[1] - cubeB_pos[1])**2)
            z_diff = abs(cubeA_pos[2] - cubeB_pos[2])

            print(f"\n  堆叠检查:")
            print(f"    XY平面距离: {xy_dist:.3f}m")
            print(f"    Z轴高度差: {z_diff:.3f}m")
            if xy_dist < 0.02 and 0.04 < z_diff < 0.06:
                print(f"    状态: ✓ 已堆叠!")
            else:
                print(f"    状态: ✗ 未堆叠")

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

    def process_command(self, cmd: str):
        """处理命令"""
        parts = cmd.lower().split()
        if not parts:
            return

        # 系统命令
        if parts[0] in ['help', '?']:
            self.print_help()
            return
        elif parts[0] == 'status':
            self.print_status()
            return
        elif parts[0] in ['quit', 'exit']:
            print("\n正在退出...")
            self.running = False
            return

        # Franka控制命令
        if parts[0] == 'franka' and len(parts) >= 3:
            try:
                # 解析机器人ID
                if parts[1] == 'both':
                    robot_ids = [0, 1]
                    cmd_start = 2
                else:
                    robot_ids = [int(parts[1])]
                    cmd_start = 2

                action = parts[cmd_start]

                # 执行动作
                if action == 'push' and len(parts) >= cmd_start + 3:
                    dx, dy = float(parts[cmd_start + 1]), float(parts[cmd_start + 2])
                    print(f"→ Franka-{robot_ids} 水平移动: [{dx:.3f}, {dy:.3f}]")
                    result = self.solver.PUSH(delta_x=dx, delta_y=dy, agent_id=robot_ids)
                    if result == -1:
                        print("❌ 规划失败！")

                elif action == 'lift' and len(parts) >= cmd_start + 2:
                    dz = float(parts[cmd_start + 1])
                    print(f"→ Franka-{robot_ids} 向上: {dz:.3f}m")
                    result = self.solver.LIFT(delta_z=dz, agent_id=robot_ids)
                    if result == -1:
                        print("❌ 规划失败！")

                elif action == 'descend' and len(parts) >= cmd_start + 2:
                    dz = float(parts[cmd_start + 1])
                    print(f"→ Franka-{robot_ids} 向下: {dz:.3f}m")
                    result = self.solver.DESCEND(delta_z=dz, agent_id=robot_ids)
                    if result == -1:
                        print("❌ 规划失败！")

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

            except (ValueError, IndexError) as e:
                print(f"❌ 命令格式错误: {e}")
                print("   输入 'help' 查看帮助")

        else:
            print(f"❌ 未知命令: {parts[0]}")
            print("   输入 'help' 查看帮助")

    def run(self):
        """主循环"""
        # 启动输入线程
        input_t = threading.Thread(target=self.input_thread, daemon=True)
        input_t.start()

        print("\n✓ 系统就绪！输入 'help' 查看指令")

        try:
            import time
            while self.running:
                # 处理命令队列
                if not self.command_queue.empty():
                    cmd = self.command_queue.get()
                    self.process_command(cmd)
                else:
                    # 没有命令时短暂休眠，避免占用CPU
                    time.sleep(0.01)

        except KeyboardInterrupt:
            print("\n\n检测到 Ctrl+C，正在退出...")
        finally:
            print("\n正在关闭...")
            self.env.close()
            print("✓ 完成！")


if __name__ == "__main__":
    print("\n双Franka堆叠方块 - 实时控制")
    print("="*70)
    controller = DualFrankaStackCubesController()
    controller.run()
