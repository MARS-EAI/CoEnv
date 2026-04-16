"""
把食物放进锅里 Demo
2x Piper + 1x Franka 协同控制

物体位置分析：
- pot（锅）: [0.445715, -0.05205, 0.08]
- chicken1: [0.400404, 0.325639, 0.0154546] - 右前方（正y）
- chicken2: [0.33982, -0.368162, 0.0167915] - 左前方（负y）

机器人位置：
- piper-0: [0., -0.25, 0] - 左前方 → 负责chicken2
- piper-1: [0., 0.25, 0] - 右前方 → 负责chicken1
- panda-0 (franka): [0.86, 0, 0.] - 后方中央（可用于辅助）
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym
import numpy as np
import json
from datetime import datetime
from tasks import *
from planner.motionplanner_openloop_piper import PiperArmMotionPlanningSolver_OpenLoop
from planner.motionplanner_openloop import PandaArmMotionPlanningSolver_OpenLoop


# 全局动作序列记录
action_sequence = []


def record_action(action_name, robots_operated, piper_0, piper_1, franka, 
                  piper_gripper_states, franka_gripper_states):
    """
    记录当前时刻的动作和机器人状态
    
    Args:
        action_name: 动作名称
        robots_operated: 操作的机器人列表 (如 ["piper-left", "franka"])
        piper_0, piper_1, franka: 机器人agent对象
        piper_gripper_states: Piper夹爪状态列表 [piper0_state, piper1_state]
        franka_gripper_states: Franka夹爪状态列表 [franka_state]
    """
    # 获取关节位置 (排除最后两个夹爪关节)
    piper_right_qpos = piper_0.robot.get_qpos()[0, :-2].cpu().numpy().tolist()  # piper-0 is piper-right
    piper_left_qpos = piper_1.robot.get_qpos()[0, :-2].cpu().numpy().tolist()   # piper-1 is piper-left
    franka_qpos = franka.robot.get_qpos()[0, :-2].cpu().numpy().tolist()
    
    # 转换夹爪状态为 -1 (闭) 或 1 (开)
    # 原始状态：1 是开，-1 是闭
    piper_right_gripper = 1 if piper_gripper_states[0] > 0 else -1
    piper_left_gripper = 1 if piper_gripper_states[1] > 0 else -1
    franka_gripper = 1 if franka_gripper_states[0] > 0 else -1
    
    record = {
        "step": len(action_sequence),
        "action": action_name,
        "robots_operated": robots_operated,
        "timestamp": datetime.now().isoformat(),
        "robot_states": {
            "franka": {
                "joint_position": franka_qpos,
                "gripper_state": franka_gripper
            },
            "piper-left": {  # piper-1 in sim
                "joint_position": piper_left_qpos,
                "gripper_state": piper_left_gripper
            },
            "piper-right": {  # piper-0 in sim
                "joint_position": piper_right_qpos,
                "gripper_state": piper_right_gripper
            }
        }
    }
    
    action_sequence.append(record)
    print(f"    [记录] Step {record['step']}: {action_name}")


def save_action_sequence(filename="action_sequence.json"):
    """保存动作序列到JSON文件"""
    output = {
        "task": "put_food_in_pot",
        "description": "把食物放进锅里任务的动作序列",
        "robot_mapping": {
            "franka": "panda-0 in sim (后方中央)",
            "piper-left": "piper-1 in sim (右前方)",
            "piper-right": "piper-0 in sim (左前方)"
        },
        "gripper_state_meaning": {
            "1": "开 (open)",
            "-1": "闭 (closed)"
        },
        "total_steps": len(action_sequence),
        "sequence": action_sequence
    }
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ 动作序列已保存到: {filename}")
    print(f"  共 {len(action_sequence)} 步")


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
        
        if isinstance(action, dict):
            for key, val in action.items():
                full_action_dict[key] = val
        else:
            key = f"{self.robot_prefix}-{self.robot_indices[0]}"
            full_action_dict[key] = action
        
        for name, (robot, gripper_idx, gripper_states) in self.all_robots_info.items():
            if name not in full_action_dict:
                qpos = robot.get_qpos()[0, :-2].cpu().numpy()
                gripper_val = gripper_states[gripper_idx]
                full_action = np.hstack([qpos, gripper_val])
                full_action_dict[name] = full_action
        
        return self.real_env.step(full_action_dict)
    
    def render_human(self):
        return self.real_env.render_human()


def main():
    print("=" * 70)
    print("🍗 把食物放进锅里 Demo (原语控制)")
    print("=" * 70)
    print("配置: 2x Piper (前方左右) + 1x Franka (后方中央)")
    print("任务: 用两个Piper机器人把食物放进锅里")
    print("=" * 70)
    
    # 创建环境
    env = gym.make(
        "PlaceChickenInPotMulti-rf",
        num_envs=1,
        obs_mode="state",
        control_mode="pd_joint_pos",
        render_mode="human",
        config="configs/table/place_chicken_in_pot_multi.yaml",
    )
    
    obs, info = env.reset(seed=0)
    print("✓ 环境创建成功")
    
    # 获取所有机器人
    agents = env.unwrapped.agent.agents
    piper_0 = agents[0]  # 左前方
    piper_1 = agents[1]  # 右前方
    franka = agents[2]   # 后方中央
    
    # 夹爪状态
    piper_gripper_states = [1.0, 1.0]
    franka_gripper_states = [1.0]
    
    # 机器人信息字典
    all_robots_info = {
        "piper-0": (piper_0.robot, 0, piper_gripper_states),
        "piper-1": (piper_1.robot, 1, piper_gripper_states),
        "panda-2": (franka.robot, 0, franka_gripper_states),
    }
    
    # ==================== 初始化Piper Planner ====================
    print("\n初始化 Piper Motion Planner...")
    piper_base_poses = [piper_0.robot.pose, piper_1.robot.pose]
    
    piper_env_wrapper = MultiRobotEnvWrapper(
        real_env=env,
        robot_prefix="piper",
        robot_indices=[0, 1],
        all_robots_info=all_robots_info,
        gripper_states_ref=piper_gripper_states
    )
    piper_env_wrapper._unwrapped = type('obj', (object,), {
        'agent': type('obj', (object,), {
            'agents': [piper_0, piper_1]
        })(),
        'scene': env.unwrapped.scene,
        'control_timestep': env.unwrapped.control_timestep,
        'render_human': env.unwrapped.render_human
    })()
    
    piper_solver = PiperArmMotionPlanningSolver_OpenLoop(
        env=piper_env_wrapper,
        debug=False,
        vis=True,
        base_pose=piper_base_poses,
        visualize_target_grasp_pose=True,
        print_env_info=False,
        is_multi_agent=True,
    )
    piper_solver.gripper_state = piper_gripper_states
    print("✓ Piper Planner 完成")
    
    # ==================== 初始化Franka Planner ====================
    print("\n初始化 Franka Motion Planner...")
    franka_base_pose = franka.robot.pose
    
    franka_env_wrapper = MultiRobotEnvWrapper(
        real_env=env,
        robot_prefix="panda",
        robot_indices=[2],
        all_robots_info=all_robots_info,
        gripper_states_ref=franka_gripper_states
    )
    franka_env_wrapper._unwrapped = type('obj', (object,), {
        'agent': franka,
        'scene': env.unwrapped.scene,
        'control_timestep': env.unwrapped.control_timestep,
        'render_human': env.unwrapped.render_human
    })()
    
    franka_solver = PandaArmMotionPlanningSolver_OpenLoop(
        env=franka_env_wrapper,
        debug=False,
        vis=True,
        base_pose=franka_base_pose,
        visualize_target_grasp_pose=True,
        print_env_info=False,
        is_multi_agent=False,
    )
    franka_solver.gripper_state = franka_gripper_states
    print("✓ Franka Planner 完成")
    
    # ==================== 获取物体位置 ====================
    pot_pos = np.array([0.395715, -0.05205, 0.10])  # 锅的位置
    chicken1_pos = np.array([0.400404, 0.325639, 0.0154546])  # 右前方食物
    chicken2_pos = np.array([0.33982, -0.368162, 0.0167915])  # 左前方食物
    
    print(f"\n物体位置:")
    print(f"  锅: {pot_pos}")
    print(f"  食物1 (右): {chicken1_pos}")
    print(f"  食物2 (左): {chicken2_pos}")
    
    # 获取机器人TCP当前位置
    tcp_piper0 = piper_0.tcp.pose.p[0].cpu().numpy()
    tcp_piper1 = piper_1.tcp.pose.p[0].cpu().numpy()
    tcp_franka = franka.tcp.pose.p[0].cpu().numpy()
    
    print(f"\n机器人TCP位置:")
    print(f"  Piper-0 (左): {tcp_piper0}")
    print(f"  Piper-1 (右): {tcp_piper1}")
    print(f"  Franka: {tcp_franka}")
    
    input("\n按 Enter 开始执行原语序列...")
    
    # 记录初始状态
    record_action("初始状态", [], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # ==================== 阶段0：Franka 打开锅盖 ====================
    print("\n" + "=" * 50)
    print("阶段0: Franka 打开锅盖")
    print("=" * 50)
    
    # 锅盖位置（在锅的正上方）
    lid_pos = np.array([pot_pos[0], pot_pos[1], pot_pos[2] + 0.08])  # 锅盖高度
    
    # 0.1 打开夹爪
    print("\n[0.1] RELEASE - Franka 打开夹爪")
    franka_solver.RELEASE(agent_id=0)
    franka_gripper_states[0] = 1  # 更新状态
    record_action("0.1 RELEASE - Franka打开夹爪", ["franka"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 0.2 移动到锅盖上方
    lid_approach = np.array([lid_pos[0], lid_pos[1], 0.25])
    delta_franka = lid_approach - tcp_franka
    print(f"\n[0.2] MOVE - Franka 移动到锅盖上方")
    print(f"      目标: {lid_approach}, 位移: {delta_franka}")
    franka_solver.MOVE(delta_x=delta_franka[0], delta_y=delta_franka[1], delta_z=delta_franka[2], agent_id=0)
    record_action("0.2 MOVE - Franka移动到锅盖上方", ["franka"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 0.3 下降到锅盖
    current_franka = franka.tcp.pose.p[0].cpu().numpy()
    descend_to_lid = current_franka[2] - (lid_pos[2] + 0.015)
    print(f"\n[0.3] DESCEND - Franka 下降到锅盖 {descend_to_lid:.3f}m")
    franka_solver.DESCEND(delta_z=descend_to_lid, agent_id=0)
    franka_gripper_states[0] = -1  # 更新状态
    record_action("0.3 DESCEND - Franka下降到锅盖", ["franka"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 0.4 夹取锅盖
    print("\n[0.4] GRASP - Franka 夹取锅盖")
    franka_solver.GRASP(target_width=-0.5, agent_id=0)
    franka_gripper_states[0] = -1  # 更新状态
    record_action("0.4 GRASP - Franka夹取锅盖", ["franka"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 0.5 抬起锅盖并保持
    print("\n[0.5] LIFT - Franka 抬起锅盖 0.36m (保持不动)")
    franka_solver.LIFT(delta_z=0.36, agent_id=0)
    record_action("0.5 LIFT - Franka抬起锅盖", ["franka"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    print("\n✓ 锅盖已打开! Franka保持举着锅盖")
    
    # ==================== 原语序列：Piper-1 抓取 chicken1 ====================
    print("\n" + "=" * 50)
    print("阶段1: Piper-1 抓取右侧食物 (chicken1)")
    print("=" * 50)
    
    # 更新TCP位置
    tcp_piper1 = piper_1.tcp.pose.p[0].cpu().numpy()
    # sim
    grasp_height = -0.02  # 抓取高度（接近桌面）
    # real world 
    # grasp_height = 0.04  # 抓取高度（接近桌面）
    
    # 1.1 打开夹爪
    print("\n[1.1] RELEASE - Piper-1 打开夹爪")
    piper_solver.RELEASE(agent_id=[1])
    piper_gripper_states[1] = 1  # 更新状态
    record_action("1.1 RELEASE - Piper-1打开夹爪", ["piper-left"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 1.2 水平移动到chicken1正上方（只移动x,y）
    delta_x1 = chicken1_pos[0] - tcp_piper1[0]
    delta_y1 = chicken1_pos[1] - tcp_piper1[1]
    print(f"\n[1.2] PUSH - Piper-1 水平移动到食物上方")
    print(f"      食物位置: {chicken1_pos[:2]}, 位移: [{delta_x1:.3f}, {delta_y1:.3f}]")
    piper_solver.PUSH(delta_x=delta_x1, delta_y=delta_y1, agent_id=[1])
    record_action("1.2 PUSH - Piper-1移动到食物上方", ["piper-left"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 1.3 竖直下降到抓取高度（分3次下降，每次1/3）
    tcp_piper1 = piper_1.tcp.pose.p[0].cpu().numpy()  # 更新位置
    descend_dist = tcp_piper1[2] - grasp_height
    descend_step = descend_dist / 3
    for step in range(3):
        print(f"\n[1.3.{step+1}] DESCEND - Piper-1 竖直下降 {descend_step:.3f}m (第{step+1}/3次)")
        piper_solver.DESCEND(delta_z=descend_step, agent_id=[1])
        record_action(f"1.3.{step+1} DESCEND - Piper-1下降(第{step+1}/3次)", ["piper-left"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 1.4 夹取
    print("\n[1.4] GRASP - Piper-1 夹取")
    piper_solver.GRASP(target_width=-0.8, agent_id=[1])
    piper_gripper_states[1] = -1  # 更新状态
    record_action("1.4 GRASP - Piper-1夹取食物", ["piper-left"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 1.5 抬起
    print(f"\n[1.5] LIFT - Piper-1 抬起 0.15m")
    piper_solver.LIFT(delta_z=0.15, agent_id=[1])
    record_action("1.5 LIFT - Piper-1抬起", ["piper-left"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 1.6 记录当前位置（放完后要回来）
    home_tcp1 = piper_1.tcp.pose.p[0].cpu().numpy().copy()
    print(f"\n[1.6] 记录Piper-1当前位置: {home_tcp1}")
    
    # 1.7 旋转夹爪45度（稍微侧着放，避免横着过去限位）
    print("\n[1.7] ROTATE - Piper-1 旋转夹爪-45度")
    piper_solver.ROTATE(delta_yaw=-np.pi/4, agent_id=[1])
    record_action("1.7 ROTATE - Piper-1旋转-45度", ["piper-left"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 1.8 移动到锅上方
    current_tcp1 = piper_1.tcp.pose.p[0].cpu().numpy()
    target_above_pot = np.array([pot_pos[0], pot_pos[1], 0.27])
    delta_to_pot = target_above_pot - current_tcp1
    print(f"\n[1.8] MOVE - Piper-1 移动到锅上方")
    print(f"      目标: {target_above_pot}, 位移: {delta_to_pot}")
    piper_solver.MOVE(delta_x=delta_to_pot[0], delta_y=delta_to_pot[1], delta_z=delta_to_pot[2], agent_id=[1])
    record_action("1.8 MOVE - Piper-1移动到锅上方", ["piper-left"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 1.9 释放食物
    print("\n[1.9] RELEASE - Piper-1 释放食物")
    piper_solver.RELEASE(agent_id=[1])
    piper_gripper_states[1] = 1  # 更新状态
    record_action("1.9 RELEASE - Piper-1释放食物", ["piper-left"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 1.10 移动回原来位置
    current_tcp1 = piper_1.tcp.pose.p[0].cpu().numpy()
    delta_back1 = home_tcp1 - current_tcp1
    print(f"\n[1.10] MOVE - Piper-1 返回原位置")
    print(f"      目标: {home_tcp1}, 位移: {delta_back1}")
    piper_solver.MOVE(delta_x=delta_back1[0], delta_y=delta_back1[1], delta_z=delta_back1[2], agent_id=[1])
    record_action("1.10 MOVE - Piper-1返回原位置", ["piper-left"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 1.11 旋转夹爪回正
    print("\n[1.11] ROTATE - Piper-1 旋转夹爪回正")
    piper_solver.ROTATE(delta_yaw=np.pi/4, agent_id=[1])
    record_action("1.11 ROTATE - Piper-1回正", ["piper-left"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # ==================== 原语序列：Piper-0 抓取 chicken2 ====================
    print("\n" + "=" * 50)
    print("阶段2: Piper-0 抓取左侧食物 (chicken2)")
    print("=" * 50)
    
    # 更新TCP位置
    tcp_piper0 = piper_0.tcp.pose.p[0].cpu().numpy()
    
    # 2.1 打开夹爪
    print("\n[2.1] RELEASE - Piper-0 打开夹爪")
    piper_solver.RELEASE(agent_id=[0])
    piper_gripper_states[0] = 1  # 更新状态
    record_action("2.1 RELEASE - Piper-0打开夹爪", ["piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 2.2 水平移动到chicken2正上方（只移动x,y）
    delta_x0 = chicken2_pos[0] - tcp_piper0[0]
    delta_y0 = chicken2_pos[1] - tcp_piper0[1]
    print(f"\n[2.2] PUSH - Piper-0 水平移动到食物上方")
    print(f"      食物位置: {chicken2_pos[:2]}, 位移: [{delta_x0:.3f}, {delta_y0:.3f}]")
    piper_solver.PUSH(delta_x=delta_x0, delta_y=delta_y0, agent_id=[0])
    record_action("2.2 PUSH - Piper-0移动到食物上方", ["piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 2.3 竖直下降到抓取高度（分3次下降，每次1/3）
    tcp_piper0 = piper_0.tcp.pose.p[0].cpu().numpy()  # 更新位置
    descend_dist_0 = tcp_piper0[2] - grasp_height
    descend_step_0 = descend_dist_0 / 3
    for step in range(3):
        print(f"\n[2.3.{step+1}] DESCEND - Piper-0 竖直下降 {descend_step_0:.3f}m (第{step+1}/3次)")
        piper_solver.DESCEND(delta_z=descend_step_0, agent_id=[0])
        record_action(f"2.3.{step+1} DESCEND - Piper-0下降(第{step+1}/3次)", ["piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 2.4 夹取
    print("\n[2.4] GRASP - Piper-0 夹取")
    piper_solver.GRASP(target_width=-0.8, agent_id=[0])
    piper_gripper_states[0] = -1  # 更新状态
    record_action("2.4 GRASP - Piper-0夹取食物", ["piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 2.5 抬起
    print(f"\n[2.5] LIFT - Piper-0 抬起 0.15m")
    piper_solver.LIFT(delta_z=0.15, agent_id=[0])
    record_action("2.5 LIFT - Piper-0抬起", ["piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 2.6 记录当前位置（放完后要回来）
    home_tcp0 = piper_0.tcp.pose.p[0].cpu().numpy().copy()
    print(f"\n[2.6] 记录Piper-0当前位置: {home_tcp0}")
    
    # 2.7 旋转夹爪45度（稍微侧着放，避免横着过去限位）
    print("\n[2.7] ROTATE - Piper-0 旋转夹爪+45度")
    piper_solver.ROTATE(delta_yaw=np.pi/4, agent_id=[0])
    record_action("2.7 ROTATE - Piper-0旋转+45度", ["piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 2.8 移动到锅上方
    current_tcp0 = piper_0.tcp.pose.p[0].cpu().numpy()
    delta_to_pot_0 = target_above_pot - current_tcp0
    print(f"\n[2.8] MOVE - Piper-0 移动到锅上方")
    print(f"      目标: {target_above_pot}, 位移: {delta_to_pot_0}")
    piper_solver.MOVE(delta_x=delta_to_pot_0[0], delta_y=delta_to_pot_0[1], delta_z=delta_to_pot_0[2], agent_id=[0])
    record_action("2.8 MOVE - Piper-0移动到锅上方", ["piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 2.9 释放食物
    print("\n[2.9] RELEASE - Piper-0 释放食物")
    piper_solver.RELEASE(agent_id=[0])
    piper_gripper_states[0] = 1  # 更新状态
    record_action("2.9 RELEASE - Piper-0释放食物", ["piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 2.10 移动回原来位置
    current_tcp0 = piper_0.tcp.pose.p[0].cpu().numpy()
    delta_back0 = home_tcp0 - current_tcp0
    print(f"\n[2.10] MOVE - Piper-0 返回原位置")
    print(f"      目标: {home_tcp0}, 位移: {delta_back0}")
    piper_solver.MOVE(delta_x=delta_back0[0], delta_y=delta_back0[1], delta_z=delta_back0[2], agent_id=[0])
    record_action("2.10 MOVE - Piper-0返回原位置", ["piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 2.11 旋转夹爪回正
    print("\n[2.11] ROTATE - Piper-0 旋转夹爪回正")
    piper_solver.ROTATE(delta_yaw=-np.pi/4, agent_id=[0])
    record_action("2.11 ROTATE - Piper-0回正", ["piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # ==================== 阶段3：Franka 放下锅盖 ====================
    print("\n" + "=" * 50)
    print("阶段3: Franka 放下锅盖")
    print("=" * 50)
    
    # 3.1 移动回锅上方
    current_franka = franka.tcp.pose.p[0].cpu().numpy()
    lid_above = np.array([pot_pos[0], pot_pos[1], 0.25])
    delta_to_lid = lid_above - current_franka
    print(f"\n[3.1] MOVE - Franka 移动回锅上方")
    print(f"      目标: {lid_above}, 位移: {delta_to_lid}")
    franka_solver.MOVE(delta_x=delta_to_lid[0], delta_y=delta_to_lid[1], delta_z=delta_to_lid[2], agent_id=0)
    record_action("3.1 MOVE - Franka移动回锅上方", ["franka"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 3.2 下降放锅盖
    print("\n[3.2] DESCEND - Franka 下降放锅盖 0.12m")
    franka_solver.DESCEND(delta_z=0.05, agent_id=0)
    franka_gripper_states[0] = 1  # 更新状态
    record_action("3.2 DESCEND - Franka下降放锅盖", ["franka"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 3.3 释放锅盖
    print("\n[3.3] RELEASE - Franka 释放锅盖")
    franka_solver.RELEASE(agent_id=0)
    franka_gripper_states[0] = 1  # 更新状态
    record_action("3.3 RELEASE - Franka释放锅盖", ["franka"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 3.4 抬起离开
    print("\n[3.4] LIFT - Franka 抬起离开 0.35m")
    franka_solver.LIFT(delta_z=0.35, agent_id=0)
    record_action("3.4 LIFT - Franka抬起离开", ["franka"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    print("\n✓ 锅盖已盖好!")
    
    # ==================== 保存动作序列 ====================
    save_action_sequence("action_sequence.json")
    
    # ==================== 完成 ====================
    print("\n" + "=" * 70)
    print("🎉 原语序列执行完成!")
    print("=" * 70)
    print("两块食物已放入锅中，锅盖已盖好")
    print("按 Ctrl+C 退出...")
    
    # while True:
    #     env.render_human()


if __name__ == "__main__":
    main()
