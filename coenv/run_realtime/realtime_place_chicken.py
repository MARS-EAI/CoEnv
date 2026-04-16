"""
实时机器臂控制 - 把鸡肉放进锅里任务
3机械臂配置：2x Piper + 1x Franka
支持通过命令行实时发送指令控制机器臂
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
from transforms3d.euler import quat2euler, euler2quat
import threading
import queue


class MultiRobotEnvWrapper:
    """环境包装器，让单独的solver能在多机器人环境中工作"""
    def __init__(self, real_env, robot_prefix, robot_indices, all_robots_info, gripper_states_ref):
        self.real_env = real_env
        self.robot_prefix = robot_prefix
        self.robot_indices = robot_indices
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
            key = f"{self.robot_prefix}-{self.robot_indices[0]}"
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


class ChickenInPotController:
    def __init__(self):
        self.command_queue = queue.Queue()
        self.running = True
        
        print("="*70)
        print("🍗 把鸡肉放进锅里 - 实时控制系统")
        print("="*70)
        print("配置: 2x Piper (前方左右) + 1x Franka (后方中央)")
        print("物体: 1x 锅 (中间) + 2x 鸡肉 (左右)")
        print("="*70)
        
        # 创建环境
        self.env = gym.make(
            "PlaceChickenInPotMulti-rf",  # 使用新的混合机器人环境
            num_envs=1,
            obs_mode="state",
            control_mode="pd_joint_pos",
            render_mode="human",
            config="configs/table/place_chicken_in_pot_multi_small.yaml",
        )
        
        
        obs, info = self.env.reset(seed=0)
        print("✓ 环境创建成功！")
        
        # 获取所有机器人
        self.agents = self.env.unwrapped.agent.agents
        self.piper_0 = self.agents[0]
        self.piper_1 = self.agents[1]
        self.franka = self.agents[2]
        
        # 夹爪状态
        self.piper_gripper_states = [1.0, 1.0]
        self.franka_gripper_states = [1.0]
        
        # 机器人信息字典
        self.all_robots_info = {
            "piper-0": (self.piper_0.robot, 0, self.piper_gripper_states),
            "piper-1": (self.piper_1.robot, 1, self.piper_gripper_states),
            "panda-2": (self.franka.robot, 0, self.franka_gripper_states),
        }
        
        # 获取机器人基座位置
        piper_base_poses = [
            self.agents[0].robot.pose,
            self.agents[1].robot.pose
        ]
        franka_base_poses = [self.agents[2].robot.pose]
        
        # 初始化 Piper Planner
        print("\n初始化 Piper Motion Planner...")
        piper_env_wrapper = MultiRobotEnvWrapper(
            real_env=self.env,
            robot_prefix="piper",
            robot_indices=[0, 1],
            all_robots_info=self.all_robots_info,
            gripper_states_ref=self.piper_gripper_states
        )
        piper_env_wrapper._unwrapped = type('obj', (object,), {
            'agent': type('obj', (object,), {
                'agents': [self.piper_0, self.piper_1]
            })(),
            'scene': self.env.unwrapped.scene,
            'control_timestep': self.env.unwrapped.control_timestep,
            'render_human': self.env.unwrapped.render_human
        })()
        
        self.piper_solver = PiperArmMotionPlanningSolver_OpenLoop(
            env=piper_env_wrapper,
            debug=False,
            vis=True,
            base_pose=piper_base_poses,
            visualize_target_grasp_pose=True,
            print_env_info=False,
            is_multi_agent=True,
        )
        self.piper_solver.gripper_state = self.piper_gripper_states
        print("✓ Piper Planner 完成")
        
        # 初始化 Franka Planner
        print("\n初始化 Franka Motion Planner...")
        franka_env_wrapper = MultiRobotEnvWrapper(
            real_env=self.env,
            robot_prefix="panda",
            robot_indices=[2],
            all_robots_info=self.all_robots_info,
            gripper_states_ref=self.franka_gripper_states
        )
        franka_env_wrapper._unwrapped = type('obj', (object,), {
            'agent': self.franka,
            'scene': self.env.unwrapped.scene,
            'control_timestep': self.env.unwrapped.control_timestep,
            'render_human': self.env.unwrapped.render_human
        })()
        
        self.franka_solver = PandaArmMotionPlanningSolver_OpenLoop(
            env=franka_env_wrapper,
            debug=False,
            vis=True,
            base_pose=franka_base_poses[0],
            visualize_target_grasp_pose=True,
            print_env_info=False,
            is_multi_agent=False,
        )
        self.franka_solver.gripper_state = self.franka_gripper_states
        print("✓ Franka Planner 完成")
        
        self.print_help()
    
    def print_help(self):
        print("\n" + "="*70)
        print("🎮 实时控制指令")
        print("="*70)
        print("\n【任务目标】")
        print("  将两块鸡肉放进中间的锅里")
        print("  - chicken1 在左侧 [-0.25, 0.3]")
        print("  - chicken2 在右侧 [0.25, 0.3]")
        print("  - pot 在中间偏后 [0.0, -0.2]")
        print("\n【机械臂位置】")
        print("  - Piper-0: 左前方 [0., -0.25]")
        print("  - Piper-1: 右前方 [0., 0.25]")
        print("  - Franka: 后方中央 [0.65, 0.]")
        print("\n【Piper 控制】(robot_id: 0 或 1, 或 'both')")
        print("  piper <id> push <dx> <dy>        - 水平移动")
        print("  piper <id> lift <dz>             - 向上移动")
        print("  piper <id> descend <dz>          - 向下移动")
        print("  piper <id> move <dx> <dy> <dz>   - 3D移动")
        print("  piper <id> rotate <yaw> [pitch] [roll]  - 旋转（度）")
        print("  piper <id> grasp <width>         - 夹爪 (-1闭, 1开)")
        print("  piper <id> release               - 打开夹爪")
        print("  piper both <command> <args>      - 同时控制")
        print("\n【Franka 控制】")
        print("  franka push <dx> <dy>            - 水平移动")
        print("  franka lift <dz>                 - 向上移动")
        print("  franka descend <dz>              - 向下移动")
        print("  franka move <dx> <dy> <dz>       - 3D移动")
        print("  franka rotate <yaw> [pitch] [roll]  - 旋转（度）")
        print("  franka grasp <width>             - 夹爪")
        print("  franka release                   - 打开夹爪")
        print("\n【系统指令】")
        print("  help / ?                         - 显示帮助")
        print("  status                           - 显示状态")
        print("  quit / exit                      - 退出")
        print("\n【示例动作序列】")
        print("  # Piper-0 抓取左侧鸡肉")
        print("  piper 0 push -0.25 0.3           # 移到chicken1上方")
        print("  piper 0 descend 0.1              # 下降")
        print("  piper 0 grasp -0.8               # 夹紧")
        print("  piper 0 lift 0.15                # 抬起")
        print("  piper 0 push 0.25 -0.5           # 移到锅上方")
        print("  piper 0 descend 0.1              # 放入")
        print("  piper 0 release                  # 释放")
        print("="*70)
    
    def print_status(self):
        """显示当前状态"""
        print("\n" + "="*70)
        print("📊 当前状态")
        print("="*70)

        # Piper状态
        for i in range(2):
            pose = self.piper_solver.env_agent[i].tcp.pose
            pos = pose.p[0].cpu().numpy()
            quat = pose.q[0].cpu().numpy()
            euler = quat2euler(quat)  # [roll, pitch, yaw]
            euler_deg = np.rad2deg(euler)

            print(f"  Piper-{i}:")
            print(f"    位置: [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]")
            print(f"    姿态 (roll, pitch, yaw): [{euler_deg[0]:.1f}°, {euler_deg[1]:.1f}°, {euler_deg[2]:.1f}°]")
            print(f"    夹爪: {self.piper_gripper_states[i]:.2f}")

        # Franka状态
        pose = self.franka.tcp.pose
        pos = pose.p[0].cpu().numpy()
        quat = pose.q[0].cpu().numpy()
        euler = quat2euler(quat)  # [roll, pitch, yaw]
        euler_deg = np.rad2deg(euler)

        print(f"  Franka:")
        print(f"    位置: [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]")
        print(f"    姿态 (roll, pitch, yaw): [{euler_deg[0]:.1f}°, {euler_deg[1]:.1f}°, {euler_deg[2]:.1f}°]")
        print(f"    夹爪: {self.franka_gripper_states[0]:.2f}")

        print("="*70)
    
    def input_thread(self):
        """独立线程处理用户输入"""
        while self.running:
            try:
                cmd = input("\n🍗 >>> ")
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
            
            # Piper 控制
            if parts[0] == 'piper':
                if len(parts) < 3:
                    print("❌ 格式: piper <id|both> <command> [args]")
                    return
                
                if parts[1] == 'both':
                    robot_ids = [0, 1]
                    cmd_start = 2
                else:
                    try:
                        robot_ids = [int(parts[1])]
                        cmd_start = 2
                    except ValueError:
                        print("❌ id 必须是 0, 1 或 'both'")
                        return
                
                action = parts[cmd_start]
                
                if action == 'push' and len(parts) >= cmd_start + 3:
                    dx, dy = float(parts[cmd_start + 1]), float(parts[cmd_start + 2])
                    print(f"→ Piper-{robot_ids} 水平移动: [{dx:.3f}, {dy:.3f}]")
                    self.piper_solver.PUSH(delta_x=dx, delta_y=dy, agent_id=robot_ids)
                
                elif action == 'lift' and len(parts) >= cmd_start + 2:
                    dz = float(parts[cmd_start + 1])
                    print(f"→ Piper-{robot_ids} 向上: {dz:.3f}m")
                    self.piper_solver.LIFT(delta_z=dz, agent_id=robot_ids)
                
                elif action == 'descend' and len(parts) >= cmd_start + 2:
                    dz = float(parts[cmd_start + 1])
                    print(f"→ Piper-{robot_ids} 向下: {dz:.3f}m")
                    self.piper_solver.DESCEND(delta_z=dz, agent_id=robot_ids)
                
                elif action == 'move' and len(parts) >= cmd_start + 4:
                    dx, dy, dz = [float(parts[cmd_start + i]) for i in range(1, 4)]
                    print(f"→ Piper-{robot_ids} 3D移动: [{dx:.3f}, {dy:.3f}, {dz:.3f}]")
                    self.piper_solver.MOVE(delta_x=dx, delta_y=dy, delta_z=dz, agent_id=robot_ids)
                
                elif action == 'rotate' and len(parts) >= cmd_start + 2:
                    # 支持1-3个参数: yaw [pitch] [roll]
                    yaw_deg = float(parts[cmd_start + 1])
                    pitch_deg = float(parts[cmd_start + 2]) if len(parts) >= cmd_start + 3 else 0.0
                    roll_deg = float(parts[cmd_start + 3]) if len(parts) >= cmd_start + 4 else 0.0

                    yaw_rad = np.deg2rad(yaw_deg)
                    pitch_rad = np.deg2rad(pitch_deg)
                    roll_rad = np.deg2rad(roll_deg)

                    print(f"→ Piper-{robot_ids} 旋转 (yaw, pitch, roll): ({yaw_deg:.1f}°, {pitch_deg:.1f}°, {roll_deg:.1f}°)")
                    self.piper_solver.ROTATE(delta_yaw=yaw_rad, delta_pitch=pitch_rad, delta_roll=roll_rad, agent_id=robot_ids)
                
                elif action == 'grasp' and len(parts) >= cmd_start + 2:
                    width = float(parts[cmd_start + 1])
                    print(f"→ Piper-{robot_ids} 夹爪: {width:.2f}")
                    self.piper_solver.GRASP(target_width=width, agent_id=robot_ids)
                
                elif action == 'release':
                    print(f"→ Piper-{robot_ids} 打开夹爪")
                    self.piper_solver.RELEASE(agent_id=robot_ids)
                
                else:
                    print(f"❌ 未知操作或参数不足")
            
            # Franka 控制
            elif parts[0] == 'franka':
                if len(parts) < 2:
                    print("❌ 格式: franka <command> [args]")
                    return
                
                action = parts[1]
                
                if action == 'push' and len(parts) >= 4:
                    dx, dy = float(parts[2]), float(parts[3])
                    print(f"→ Franka 水平移动: [{dx:.3f}, {dy:.3f}]")
                    self.franka_solver.PUSH(delta_x=dx, delta_y=dy, agent_id=0)
                
                elif action == 'lift' and len(parts) >= 3:
                    dz = float(parts[2])
                    print(f"→ Franka 向上: {dz:.3f}m")
                    result = self.franka_solver.LIFT(delta_z=dz, agent_id=0)
                    if result == -1:
                        print("❌ 规划失败！尝试减小距离")
                
                elif action == 'descend' and len(parts) >= 3:
                    dz = float(parts[2])
                    print(f"→ Franka 向下: {dz:.3f}m")
                    self.franka_solver.DESCEND(delta_z=dz, agent_id=0)
                
                elif action == 'move' and len(parts) >= 5:
                    dx, dy, dz = [float(parts[i]) for i in range(2, 5)]
                    print(f"→ Franka 3D移动: [{dx:.3f}, {dy:.3f}, {dz:.3f}]")
                    self.franka_solver.MOVE(delta_x=dx, delta_y=dy, delta_z=dz, agent_id=0)
                
                elif action == 'rotate' and len(parts) >= 3:
                    # 支持1-3个参数: yaw [pitch] [roll]
                    yaw_deg = float(parts[2])
                    pitch_deg = float(parts[3]) if len(parts) >= 4 else 0.0
                    roll_deg = float(parts[4]) if len(parts) >= 5 else 0.0

                    yaw_rad = np.deg2rad(yaw_deg)
                    pitch_rad = np.deg2rad(pitch_deg)
                    roll_rad = np.deg2rad(roll_deg)

                    print(f"→ Franka 旋转 (yaw, pitch, roll): ({yaw_deg:.1f}°, {pitch_deg:.1f}°, {roll_deg:.1f}°)")
                    self.franka_solver.ROTATE(delta_yaw=yaw_rad, delta_pitch=pitch_rad, delta_roll=roll_rad, agent_id=0)
                
                elif action == 'grasp' and len(parts) >= 3:
                    width = float(parts[2])
                    print(f"→ Franka 夹爪: {width:.2f}")
                    self.franka_solver.GRASP(target_width=width, agent_id=0)
                
                elif action == 'release':
                    print(f"→ Franka 打开夹爪")
                    self.franka_solver.RELEASE(agent_id=0)
                
                else:
                    print(f"❌ 未知操作或参数不足")
            
            else:
                print(f"❌ 未知机器人: {parts[0]}")
                print("   支持: piper, franka")
        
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
                    qpos = self.piper_solver.robot[id].get_qpos()[0, :-2].cpu().numpy()
                    action = np.hstack([qpos, self.piper_gripper_states[id]])
                    action_dict[f"piper-{id}"] = action
                
                qpos = self.franka_solver.robot[0].get_qpos()[0, :-2].cpu().numpy()
                action = np.hstack([qpos, self.franka_gripper_states[0]])
                action_dict[f"panda-2"] = action
                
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
    print("\n🍗 把鸡肉放进锅里 - 实时控制")
    print("="*70)
    controller = ChickenInPotController()
    controller.run()
