"""
实时机器臂控制脚本
支持通过命令行实时发送指令控制 Piper 和 Franka 机器臂
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym
import numpy as np
import sapien
from tasks import *
from planner.motionplanner_openloop_piper import PiperArmMotionPlanningSolver_OpenLoop
from planner.motionplanner_openloop import PandaArmMotionPlanningSolver_OpenLoop
import threading
import queue
from typing import Union, List
from transforms3d.euler import quat2euler, euler2quat


class MultiRobotEnvWrapper:
    """
    环境包装器，用于让单独的 solver 能够在多机器人环境中工作。
    它会自动补充其他机器人的动作（保持当前位置）。
    """
    def __init__(self, real_env, robot_prefix, robot_indices, all_robots_info, gripper_states_ref):
        """
        Args:
            real_env: 真实的 gymnasium 环境
            robot_prefix: 这个 solver 控制的机器人前缀（如 "piper" 或 "panda"）
            robot_indices: 这个 solver 控制的机器人在环境中的索引列表
            all_robots_info: 所有机器人的信息字典 {name: (robot_obj, gripper_state_ref)}
            gripper_states_ref: 夹爪状态引用列表
        """
        self.real_env = real_env
        self.robot_prefix = robot_prefix
        self.robot_indices = robot_indices
        self.all_robots_info = all_robots_info
        self.gripper_states_ref = gripper_states_ref
        
        # 代理 unwrapped 属性
        self._unwrapped = real_env.unwrapped
    
    @property
    def unwrapped(self):
        return self._unwrapped
    
    def step(self, action):
        """
        接收部分 action，补充其他机器人的动作，然后调用真实环境的 step
        """
        full_action_dict = {}
        
        # 添加这个 solver 发送的动作
        if isinstance(action, dict):
            for key, val in action.items():
                full_action_dict[key] = val
        else:
            # 单机器人情况
            key = f"{self.robot_prefix}-{self.robot_indices[0]}"
            full_action_dict[key] = action
        
        # 补充其他机器人的动作（保持当前位置）
        for name, (robot, gripper_idx, gripper_states) in self.all_robots_info.items():
            if name not in full_action_dict:
                qpos = robot.get_qpos()[0, :-2].cpu().numpy()
                gripper_val = gripper_states[gripper_idx]
                full_action = np.hstack([qpos, gripper_val])
                full_action_dict[name] = full_action
        
        return self.real_env.step(full_action_dict)
    
    def render_human(self):
        return self.real_env.render_human()


class RealtimeRobotController:
    def __init__(self):
        self.command_queue = queue.Queue()
        self.running = True
        
        print("="*70)
        print("初始化混合机器人环境：2x Piper + 1x Franka")
        print("="*70)
        
        # 创建环境（使用没有杯子的干净配置）
        self.env = gym.make(
            "PlaceCubeInCupPiper-rf",
            num_envs=1,
            obs_mode="state",
            control_mode="pd_joint_pos",
            render_mode="human",
            config="configs/table/piper_franka_clean.yaml",
        )
        
        obs, info = self.env.reset(seed=0)
        print("✓ 环境创建成功！")
        
        # 获取所有机器人
        self.agents = self.env.unwrapped.agent.agents
        self.piper_0 = self.agents[0]
        self.piper_1 = self.agents[1]
        self.franka = self.agents[2]
        
        # 存储夹爪状态
        self.piper_gripper_states = [1.0, 1.0]  # 两个 Piper 的夹爪状态
        self.franka_gripper_states = [1.0]  # Franka 的夹爪状态
        
        # 所有机器人信息（用于环境包装器）
        self.all_robots_info = {
            "piper-0": (self.piper_0.robot, 0, self.piper_gripper_states),
            "piper-1": (self.piper_1.robot, 1, self.piper_gripper_states),
            "panda-2": (self.franka.robot, 0, self.franka_gripper_states),
        }
        
        # 获取机器人基座位置（必须与配置文件中的 ppos.p 和 ppos.q 严格一致）
        piper_base_poses = [
            self.agents[0].robot.pose,
            self.agents[1].robot.pose    # piper-1
        ]
        # panda-2 的配置：p=[0.65, 0, 0.], q=[0., 0., 3.1415926536] (180度旋转)
        franka_base_poses = [
            self.agents[2].robot.pose  # panda-2
        ]
        
        # 创建 Piper 环境包装器
        piper_env_wrapper = MultiRobotEnvWrapper(
            real_env=self.env,
            robot_prefix="piper",
            robot_indices=[0, 1],
            all_robots_info=self.all_robots_info,
            gripper_states_ref=self.piper_gripper_states
        )
        # 设置包装器的 agent 属性
        piper_env_wrapper._unwrapped = type('obj', (object,), {
            'agent': type('obj', (object,), {
                'agents': [self.piper_0, self.piper_1]
            })(),
            'scene': self.env.unwrapped.scene,
            'control_timestep': self.env.unwrapped.control_timestep,
            'render_human': self.env.unwrapped.render_human
        })()
        
        # 初始化 Piper Motion Planner
        print("\n初始化 Piper Motion Planner...")
        self.piper_solver = PiperArmMotionPlanningSolver_OpenLoop(
            env=piper_env_wrapper,
            debug=False,
            vis=True,
            base_pose=piper_base_poses,
            visualize_target_grasp_pose=True,
            print_env_info=False,
            is_multi_agent=True,
        )
        # 同步夹爪状态引用
        self.piper_solver.gripper_state = self.piper_gripper_states
        print("✓ Piper Planner 初始化完成")
        
        # 创建 Franka 环境包装器
        franka_env_wrapper = MultiRobotEnvWrapper(
            real_env=self.env,
            robot_prefix="panda",
            robot_indices=[2],
            all_robots_info=self.all_robots_info,
            gripper_states_ref=self.franka_gripper_states
        )
        # 设置包装器的 agent 属性
        franka_env_wrapper._unwrapped = type('obj', (object,), {
            'agent': self.franka,
            'scene': self.env.unwrapped.scene,
            'control_timestep': self.env.unwrapped.control_timestep,
            'render_human': self.env.unwrapped.render_human
        })()
        
        # 初始化 Franka Motion Planner
        print("\n初始化 Franka Motion Planner...")
        self.franka_solver = PandaArmMotionPlanningSolver_OpenLoop(
            env=franka_env_wrapper,
            debug=False,
            vis=True,
            base_pose=franka_base_poses[0],
            visualize_target_grasp_pose=True,
            print_env_info=False,
            is_multi_agent=False,
        )
        # 同步夹爪状态引用
        self.franka_solver.gripper_state = self.franka_gripper_states
        print("✓ Franka Planner 初始化完成")
        
        self.print_help()
    
    def print_help(self):
        print("\n" + "="*70)
        print("实时机器臂控制系统")
        print("="*70)
        print("\n可用指令格式：")
        print("\n【Piper 控制】(robot_id: 0 或 1)")
        print("  piper <robot_id> push <dx> <dy>          - 水平移动")
        print("  piper <robot_id> lift <dz>               - 向上移动")
        print("  piper <robot_id> descend <dz>            - 向下移动")
        print("  piper <robot_id> move <dx> <dy> <dz>     - 3D移动")
        print("  piper <robot_id> rotate <angle_deg>      - 旋转（角度制）")
        print("  piper <robot_id> grasp <width>           - 夹爪控制 (-1完全闭合, 1完全打开)")
        print("  piper <robot_id> release                 - 打开夹爪")
        print("  piper both <command> <args>              - 同时控制两个Piper")
        print("\n【Franka 控制】")
        print("  franka push <dx> <dy>                    - 水平移动")
        print("  franka lift <dz>                         - 向上移动")
        print("  franka descend <dz>                      - 向下移动")
        print("  franka move <dx> <dy> <dz>               - 3D移动")
        print("  franka rotate <angle_deg>                - 旋转（角度制）")
        print("  franka grasp <width>                     - 夹爪控制 (-1完全闭合, 1完全打开)")
        print("  franka release                           - 打开夹爪")
        print("\n【系统指令】")
        print("  help                                     - 显示此帮助")
        print("  quit / exit                              - 退出程序")
        print("\n【示例】")
        print("  piper 0 lift 0.1                         - Piper-0 向上移动 0.1m")
        print("  piper 1 push 0.05 0.0                    - Piper-1 向前移动 0.05m")
        print("  piper both grasp -0.8                    - 两个Piper同时夹紧")
        print("  franka lift 0.15                         - Franka 向上移动 0.15m")
        print("  franka move 0.1 0.0 -0.05                - Franka 3D移动")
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
            if parts[0] in ['quit', 'exit']:
                self.running = False
                return
            
            if parts[0] == 'help':
                self.print_help()
                return
            
            # Piper 控制
            if parts[0] == 'piper':
                if len(parts) < 3:
                    print("❌ 指令格式错误！使用 'help' 查看帮助")
                    return
                
                # 处理 robot_id
                if parts[1] == 'both':
                    robot_ids = [0, 1]
                    cmd_start = 2
                else:
                    try:
                        robot_ids = [int(parts[1])]
                        cmd_start = 2
                    except ValueError:
                        print("❌ robot_id 必须是 0, 1 或 'both'")
                        return
                
                if len(parts) <= cmd_start:
                    print("❌ 缺少操作指令")
                    return
                
                action = parts[cmd_start]
                
                # 执行 Piper 指令
                if action == 'push':
                    if len(parts) < cmd_start + 3:
                        print("❌ push 需要两个参数: <dx> <dy>")
                        return
                    dx, dy = float(parts[cmd_start + 1]), float(parts[cmd_start + 2])
                    print(f"→ Piper-{robot_ids} 水平移动: dx={dx}, dy={dy}")
                    self.piper_solver.PUSH(delta_x=dx, delta_y=dy, agent_id=robot_ids)
                
                elif action == 'lift':
                    if len(parts) < cmd_start + 2:
                        print("❌ lift 需要一个参数: <dz>")
                        return
                    dz = float(parts[cmd_start + 1])
                    print(f"→ Piper-{robot_ids} 向上移动: dz={dz}")
                    self.piper_solver.LIFT(delta_z=dz, agent_id=robot_ids)
                
                elif action == 'descend':
                    if len(parts) < cmd_start + 2:
                        print("❌ descend 需要一个参数: <dz>")
                        return
                    dz = float(parts[cmd_start + 1])
                    print(f"→ Piper-{robot_ids} 向下移动: dz={dz}")
                    self.piper_solver.DESCEND(delta_z=dz, agent_id=robot_ids)
                
                elif action == 'move':
                    if len(parts) < cmd_start + 4:
                        print("❌ move 需要三个参数: <dx> <dy> <dz>")
                        return
                    dx, dy, dz = float(parts[cmd_start + 1]), float(parts[cmd_start + 2]), float(parts[cmd_start + 3])
                    print(f"→ Piper-{robot_ids} 3D移动: dx={dx}, dy={dy}, dz={dz}")
                    self.piper_solver.MOVE(delta_x=dx, delta_y=dy, delta_z=dz, agent_id=robot_ids)
                
                elif action == 'rotate':
                    if len(parts) < cmd_start + 2:
                        print("❌ rotate 需要一个参数: <angle_deg>")
                        return
                    angle_deg = float(parts[cmd_start + 1])
                    angle_rad = np.deg2rad(angle_deg)
                    print(f"→ Piper-{robot_ids} 旋转: {angle_deg}°")
                    self.piper_solver.ROTATE(delta_yaw=angle_rad, agent_id=robot_ids)
                
                elif action == 'grasp':
                    if len(parts) < cmd_start + 2:
                        print("❌ grasp 需要一个参数: <width> (-1到1)")
                        return
                    width = float(parts[cmd_start + 1])
                    print(f"→ Piper-{robot_ids} 夹爪调整: width={width}")
                    self.piper_solver.GRASP(target_width=width, agent_id=robot_ids)
                
                elif action == 'release':
                    print(f"→ Piper-{robot_ids} 打开夹爪")
                    self.piper_solver.RELEASE(agent_id=robot_ids)
                
                else:
                    print(f"❌ 未知的 Piper 操作: {action}")
            
            # Franka 控制
            elif parts[0] == 'franka':
                if len(parts) < 2:
                    print("❌ 指令格式错误！使用 'help' 查看帮助")
                    return
                
                action = parts[1]
                
                # 执行 Franka 指令
                if action == 'push':
                    if len(parts) < 4:
                        print("❌ push 需要两个参数: <dx> <dy>")
                        return
                    dx, dy = float(parts[2]), float(parts[3])
                    print(f"→ Franka 水平移动: dx={dx}, dy={dy}")
                    self.franka_solver.PUSH(delta_x=dx, delta_y=dy, agent_id=0)
                
                elif action == 'lift':
                    if len(parts) < 3:
                        print("❌ lift 需要一个参数: <dz>")
                        return
                    dz = float(parts[2])
                    # 打印当前位置用于调试
                    current_pose = self.franka.tcp.pose
                    current_pos = current_pose.p[0].cpu().numpy()
                    print(f"→ Franka 当前位置: {current_pos}")
                    print(f"→ Franka 目标位置: {current_pos + np.array([0, 0, dz])}")
                    print(f"→ Franka 向上移动: dz={dz}")
                    result = self.franka_solver.LIFT(delta_z=dz, agent_id=0)
                    if result == -1:
                        print("❌ Motion planning 失败！尝试减小移动距离或检查是否有碰撞。")
                
                elif action == 'descend':
                    if len(parts) < 3:
                        print("❌ descend 需要一个参数: <dz>")
                        return
                    dz = float(parts[2])
                    print(f"→ Franka 向下移动: dz={dz}")
                    self.franka_solver.DESCEND(delta_z=dz, agent_id=0)
                
                elif action == 'move':
                    if len(parts) < 5:
                        print("❌ move 需要三个参数: <dx> <dy> <dz>")
                        return
                    dx, dy, dz = float(parts[2]), float(parts[3]), float(parts[4])
                    print(f"→ Franka 3D移动: dx={dx}, dy={dy}, dz={dz}")
                    self.franka_solver.MOVE(delta_x=dx, delta_y=dy, delta_z=dz, agent_id=0)
                
                elif action == 'rotate':
                    if len(parts) < 3:
                        print("❌ rotate 需要一个参数: <angle_deg>")
                        return
                    angle_deg = float(parts[2])
                    angle_rad = np.deg2rad(angle_deg)
                    print(f"→ Franka 旋转: {angle_deg}°")
                    self.franka_solver.ROTATE(delta_yaw=angle_rad, agent_id=0)
                
                elif action == 'grasp':
                    if len(parts) < 3:
                        print("❌ grasp 需要一个参数: <width> (-1到1)")
                        return
                    width = float(parts[2])
                    print(f"→ Franka 夹爪调整: width={width}")
                    self.franka_solver.GRASP(target_width=width, agent_id=0)
                
                elif action == 'release':
                    print(f"→ Franka 打开夹爪")
                    self.franka_solver.RELEASE(agent_id=0)
                
                else:
                    print(f"❌ 未知的 Franka 操作: {action}")
            
            else:
                print(f"❌ 未知的机器人类型: {parts[0]}")
                print("   支持的类型: piper, franka")
        
        except Exception as e:
            print(f"❌ 执行指令时出错: {e}")
            import traceback
            traceback.print_exc()
    
    def run(self):
        """主循环"""
        # 启动输入线程
        input_thread = threading.Thread(target=self.input_thread, daemon=True)
        input_thread.start()
        
        print("\n✓ 实时控制系统已启动！")
        print("  输入指令来控制机器臂，输入 'help' 查看帮助")
        
        try:
            while self.running:
                # 检查是否有新指令
                try:
                    cmd = self.command_queue.get(timeout=0.01)
                    self.parse_and_execute_command(cmd)
                except queue.Empty:
                    pass
                
                # 保持当前位置并渲染
                action_dict = {}
                
                # Piper robots
                for id in range(2):
                    qpos = self.piper_solver.robot[id].get_qpos()[0, :-2].cpu().numpy()
                    action = np.hstack([qpos, self.piper_gripper_states[id]])
                    action_dict[f"piper-{id}"] = action
                
                # Franka robot
                qpos = self.franka_solver.robot[0].get_qpos()[0, :-2].cpu().numpy()
                action = np.hstack([qpos, self.franka_gripper_states[0]])
                action_dict[f"panda-2"] = action
                
                try:
                    obs, reward, terminated, truncated, info = self.env.step(action_dict)
                    self.env.render_human()
                except AttributeError as e:
                    # 忽略渲染错误
                    if "'NoneType' object has no attribute 'should_close'" in str(e):
                        pass
                    else:
                        raise
        
        except KeyboardInterrupt:
            print("\n\n⚠ 用户中断")
        
        finally:
            print("\n正在关闭环境...")
            self.env.close()
            print("✓ 完成！")


if __name__ == "__main__":
    controller = RealtimeRobotController()
    controller.run()
