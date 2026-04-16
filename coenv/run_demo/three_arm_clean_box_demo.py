"""
清洁盒子 Demo
2x Piper 协同抬起盒子 + Franka 用刷子刷盒子

物体位置分析：
- long_box（长盒子）: [0.399144, 2.92442e-05, 0.0152758] - 中间
- brush（刷子）: [0.552279, 0.366121, 0.0189949] - 右侧

机器人位置：
- piper-0: [0., -0.25, 0] - 左侧
- piper-1: [0., 0.25, 0] - 右侧
- panda-0 (franka): [0.86, 0, 0.] - 后方中央

任务流程：
1. 两个Piper同时抓取盒子两端
2. Franka抓取刷子
3. Piper同时抬起盒子
4. Franka用刷子在盒子上刷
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
    """记录当前时刻的动作和机器人状态"""
    piper_right_qpos = piper_0.robot.get_qpos()[0, :-2].cpu().numpy().tolist()
    piper_left_qpos = piper_1.robot.get_qpos()[0, :-2].cpu().numpy().tolist()
    franka_qpos = franka.robot.get_qpos()[0, :-2].cpu().numpy().tolist()
    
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
            "piper-left": {
                "joint_position": piper_left_qpos,
                "gripper_state": piper_left_gripper
            },
            "piper-right": {
                "joint_position": piper_right_qpos,
                "gripper_state": piper_right_gripper
            }
        }
    }
    
    action_sequence.append(record)
    print(f"    [记录] Step {record['step']}: {action_name}")


def save_action_sequence(filename="clean_box_action_sequence.json"):
    """保存动作序列到JSON文件"""
    output = {
        "task": "clean_box",
        "description": "清洁盒子任务的动作序列",
        "robot_mapping": {
            "franka": "panda-0 in sim (后方中央)",
            "piper-left": "piper-1 in sim (右侧)",
            "piper-right": "piper-0 in sim (左侧)"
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
    print("🧹 清洁盒子 Demo (原语控制)")
    print("=" * 70)
    print("配置: 2x Piper (协同抬盒子) + 1x Franka (刷子)")
    print("任务: 两个Piper抬起盒子，Franka用刷子刷")
    print("=" * 70)
    
    # 创建环境
    env = gym.make(
        "CleanBox-rf",
        num_envs=1,
        obs_mode="state",
        control_mode="pd_joint_pos",
        render_mode="human",
        config="configs/table/clean_box.yaml",
    )
    
    obs, info = env.reset(seed=0)
    print("✓ 环境创建成功")
    
    # 获取所有机器人
    agents = env.unwrapped.agent.agents
    piper_0 = agents[0]  # 左侧
    piper_1 = agents[1]  # 右侧
    franka = agents[2]   # 后方中央
    
    # 夹爪状态
    piper_gripper_states = [1.0, 1.0]
    franka_gripper_states = [1.0]
    
    # 机器人信息字典（注意：panda的uid是panda-2，因为它是第3个agent）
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
        visualize_target_grasp_pose=False,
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
        robot_indices=[2],  # panda是第3个agent，索引为2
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
        visualize_target_grasp_pose=False,
        print_env_info=False,
        is_multi_agent=False,
    )
    franka_solver.gripper_state = franka_gripper_states
    print("✓ Franka Planner 完成")
    
    # ==================== 获取物体位置 ====================
    # 盒子位置和尺寸（从yaml分析）
    box_pos = np.array([0.359144, 0.0, 0.0152758])
    box_length_y = 0.40  # 盒子在y方向的长度
    
    # 刷子位置
    brush_pos = np.array([0.552279, 0.366121, 0.0189949])
    
    # 盒子两端的抓取点（piper-0抓左端，piper-1抓右端）
    # 抓取位置更靠近盒子两端，距离中心更远
    box_left_grasp = np.array([box_pos[0], box_pos[1] - box_length_y/2 - 0.02, box_pos[2]])
    box_right_grasp = np.array([box_pos[0], box_pos[1] + box_length_y/2 + 0.02, box_pos[2]])
    
    print(f"\n物体位置:")
    print(f"  盒子中心: {box_pos}")
    print(f"  盒子左端抓取点: {box_left_grasp}")
    print(f"  盒子右端抓取点: {box_right_grasp}")
    print(f"  刷子: {brush_pos}")
    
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
    
    # ==================== 阶段1：两个Piper同时准备抓取盒子 ====================
    print("\n" + "=" * 50)
    print("阶段1: 两个Piper同时移动到盒子两端")
    print("=" * 50)
    
    grasp_height = 0.01  # 抓取高度
    
    # 1.1 两个Piper同时打开夹爪
    print("\n[1.1] RELEASE - 两个Piper同时打开夹爪")
    piper_solver.RELEASE(agent_id=[0, 1])
    piper_gripper_states[0] = 1
    piper_gripper_states[1] = 1
    record_action("1.1 RELEASE - 双Piper打开夹爪", ["piper-left", "piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    while 1:
        env.render()
        env.render_human()
    # 1.2 两个Piper同时水平移动到盒子两端上方
    tcp_piper0 = piper_0.tcp.pose.p[0].cpu().numpy()
    tcp_piper1 = piper_1.tcp.pose.p[0].cpu().numpy()
    
    delta_x0 = box_left_grasp[0] - tcp_piper0[0]
    delta_y0 = box_left_grasp[1] - tcp_piper0[1]
    delta_x1 = box_right_grasp[0] - tcp_piper1[0]
    delta_y1 = box_right_grasp[1] - tcp_piper1[1]
    
    print(f"\n[1.2] PUSH - 两个Piper同时移动到盒子两端上方")
    print(f"      Piper-0 移动: [{delta_x0:.3f}, {delta_y0:.3f}]")
    print(f"      Piper-1 移动: [{delta_x1:.3f}, {delta_y1:.3f}]")
    piper_solver.PUSH(delta_x=[delta_x0, delta_x1], delta_y=[delta_y0, delta_y1], agent_id=[0, 1])
    record_action("1.2 PUSH - 双Piper移动到盒子上方", ["piper-left", "piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 1.2.5 两个Piper同时旋转夹爪60度（便于抓取盒子）
    rotate_angle = np.deg2rad(80)  # 60度
    print(f"\n[1.2.5] ROTATE - 两个Piper同时旋转夹爪60度")
    piper_solver.ROTATE(delta_yaw=[rotate_angle, -rotate_angle], agent_id=[0, 1])
    record_action("1.2.5 ROTATE - 双Piper旋转夹爪60度", ["piper-left", "piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 1.3 两个Piper同时下降到抓取高度
    tcp_piper0 = piper_0.tcp.pose.p[0].cpu().numpy()
    tcp_piper1 = piper_1.tcp.pose.p[0].cpu().numpy()
    descend_0 = tcp_piper0[2] - grasp_height
    descend_1 = tcp_piper1[2] - grasp_height
    
    print(f"\n[1.3] DESCEND - 两个Piper同时下降")
    print(f"      Piper-0 下降: {descend_0:.3f}m")
    print(f"      Piper-1 下降: {descend_1:.3f}m")
    piper_solver.DESCEND(delta_z=[descend_0, descend_1], agent_id=[0, 1])
    record_action("1.3 DESCEND - 双Piper下降到盒子", ["piper-left", "piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 1.4 两个Piper同时夹取盒子
    print("\n[1.4] GRASP - 两个Piper同时夹取盒子")
    piper_solver.GRASP(target_width=[-0.8, -0.8], agent_id=[0, 1])
    piper_gripper_states[0] = -1
    piper_gripper_states[1] = -1
    record_action("1.4 GRASP - 双Piper夹取盒子", ["piper-left", "piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    print("\n✓ 两个Piper已抓住盒子两端!")
    
    # ==================== 阶段2：Franka抓取刷子 ====================
    print("\n" + "=" * 50)
    print("阶段2: Franka抓取刷子")
    print("=" * 50)
    
    # 2.1 Franka打开夹爪
    print("\n[2.1] RELEASE - Franka打开夹爪")
    franka_solver.RELEASE(agent_id=0)
    franka_gripper_states[0] = 1
    record_action("2.1 RELEASE - Franka打开夹爪", ["franka"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 2.2 Franka移动到刷子上方
    tcp_franka = franka.tcp.pose.p[0].cpu().numpy()
    brush_approach = np.array([brush_pos[0], brush_pos[1], 0.25])
    delta_franka = brush_approach - tcp_franka
    
    print(f"\n[2.2] MOVE - Franka移动到刷子上方")
    print(f"      目标: {brush_approach}, 位移: {delta_franka}")
    franka_solver.MOVE(delta_x=delta_franka[0], delta_y=delta_franka[1], delta_z=delta_franka[2], agent_id=0)
    record_action("2.2 MOVE - Franka移动到刷子上方", ["franka"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 2.3 Franka下降到刷子
    tcp_franka = franka.tcp.pose.p[0].cpu().numpy()
    descend_to_brush = tcp_franka[2] - (brush_pos[2])
    print(f"\n[2.3] DESCEND - Franka下降到刷子 {descend_to_brush:.3f}m")
    franka_solver.DESCEND(delta_z=descend_to_brush, agent_id=0)
    record_action("2.3 DESCEND - Franka下降到刷子", ["franka"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 2.4 Franka夹取刷子
    print("\n[2.4] GRASP - Franka夹取刷子")
    franka_solver.GRASP(target_width=-0.5, agent_id=0)
    franka_gripper_states[0] = -1
    record_action("2.4 GRASP - Franka夹取刷子", ["franka"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 2.4 Franka夹取刷子
    print("\n[2.4] GRASP - Franka夹取刷子")
    franka_solver.GRASP(target_width=-0.5, agent_id=0)
    franka_gripper_states[0] = -1
    record_action("2.4 GRASP - Franka夹取刷子", ["franka"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 2.4 Franka夹取刷子
    print("\n[2.4] GRASP - Franka夹取刷子")
    franka_solver.GRASP(target_width=-0.5, agent_id=0)
    franka_gripper_states[0] = -1
    record_action("2.4 GRASP - Franka夹取刷子", ["franka"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 2.5 Franka抬起刷子
    print("\n[2.5] LIFT - Franka抬起刷子 0.2m")
    franka_solver.LIFT(delta_z=0.2, agent_id=0)
    record_action("2.5 LIFT - Franka抬起刷子", ["franka"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    print("\n✓ Franka已抓住刷子!")
    
    # ==================== 阶段3：两个Piper同时抬起盒子 ====================
    print("\n" + "=" * 50)
    print("阶段3: 两个Piper同时抬起盒子")
    print("=" * 50)
    
    lift_height = 0.15  # 抬起高度
    
    print(f"\n[3.1] LIFT - 两个Piper同时抬起盒子 {lift_height}m")
    piper_solver.LIFT(delta_z=[lift_height, lift_height], agent_id=[0, 1])
    record_action("3.1 LIFT - 双Piper抬起盒子", ["piper-left", "piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 记录Piper抬起后的目标位置（用于后续保持）
    piper0_hold_pos = piper_0.tcp.pose.p[0].cpu().numpy().copy()
    piper1_hold_pos = piper_1.tcp.pose.p[0].cpu().numpy().copy()
    print(f"    记录Piper保持位置: Piper-0={piper0_hold_pos}, Piper-1={piper1_hold_pos}")
    
    print("\n✓ 盒子已被抬起!")
    
    # ==================== 阶段4：Franka用刷子刷盒子 ====================
    print("\n" + "=" * 50)
    print("阶段4: Franka用刷子刷盒子 (Piper持续保持)")
    print("=" * 50)
    
    # 辅助函数：让Piper移动到保持位置
    def piper_hold():
        """让Piper移动到记录的保持位置"""
        tcp0 = piper_0.tcp.pose.p[0].cpu().numpy()
        tcp1 = piper_1.tcp.pose.p[0].cpu().numpy()
        delta0 = piper0_hold_pos - tcp0
        delta1 = piper1_hold_pos - tcp1
        # 只有位移足够大时才移动，避免路径规划失败
        if np.linalg.norm(delta0) > 0.01 or np.linalg.norm(delta1) > 0.01:
            piper_solver.MOVE(delta_x=[delta0[0], delta1[0]], 
                            delta_y=[delta0[1], delta1[1]], 
                            delta_z=[delta0[2], delta1[2]], 
                            agent_id=[0, 1])
    
    # 获取盒子当前位置（抬起后的位置）
    box_lifted_z = box_pos[2] + lift_height + 0.08  # 盒子顶部高度
    
    # 4.0 Franka先抬高避免碰到Piper
    print("\n[4.0] LIFT - Franka先抬高0.30m避免碰撞")
    franka_solver.LIFT(delta_z=0.30, agent_id=0)
    piper_hold()
    record_action("4.0 LIFT - Franka抬高避撞", ["franka", "piper-left", "piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 4.1 Franka移动到盒子上方，同时Piper保持
    tcp_franka = franka.tcp.pose.p[0].cpu().numpy()
    brush_start = np.array([box_pos[0], box_pos[1] - 0.04, box_lifted_z + 0.15])  # 更高的起始位置
    delta_to_box = brush_start - tcp_franka
    
    print(f"\n[4.1] MOVE - Franka移动到盒子上方起始位置 + Piper保持")
    print(f"      目标: {brush_start}")
    franka_solver.MOVE(delta_x=delta_to_box[0], delta_y=delta_to_box[1], delta_z=delta_to_box[2], agent_id=0)
    piper_hold()
    record_action("4.1 MOVE - Franka移动到盒子上方", ["franka", "piper-left", "piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 4.2 Franka下降接触盒子表面，同时Piper保持
    print("\n[4.2] DESCEND - Franka下降接触盒子表面 0.16m + Piper保持")
    franka_solver.DESCEND(delta_z=0.16, agent_id=0)
    piper_hold()
    record_action("4.2 DESCEND - Franka接触盒子", ["franka", "piper-left", "piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 4.3-4.8 来回刷3次，每次刷的时候Piper都持续保持
    brush_stroke = 0.08  # 每次刷的距离（减小摆动幅度）
    
    for i in range(3):
        # 向右刷，同时Piper保持
        print(f"\n[4.{3+i*2}] PUSH - Franka向右刷 {brush_stroke}m (第{i+1}次) + Piper保持")
        franka_solver.PUSH(delta_x=0, delta_y=brush_stroke, agent_id=0)
        piper_hold()
        record_action(f"4.{3+i*2} PUSH - Franka向右刷(第{i+1}次)", ["franka", "piper-left", "piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
        
        # 向左刷回来，同时Piper保持
        print(f"\n[4.{4+i*2}] PUSH - Franka向左刷回 {brush_stroke}m + Piper保持")
        franka_solver.PUSH(delta_x=0, delta_y=-brush_stroke, agent_id=0)
        piper_hold()
        record_action(f"4.{4+i*2} PUSH - Franka向左刷回(第{i+1}次)", ["franka", "piper-left", "piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    print("\n✓ 刷刷刷完成!")
    
    # ==================== 阶段5：收尾 ====================
    print("\n" + "=" * 50)
    print("阶段5: 收尾")
    print("=" * 50)
    
    # 5.1 Franka抬起离开
    print("\n[5.1] LIFT - Franka抬起离开 0.15m")
    franka_solver.LIFT(delta_z=0.15, agent_id=0)
    record_action("5.1 LIFT - Franka抬起离开", ["franka"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 5.2 两个Piper放下盒子
    print(f"\n[5.2] DESCEND - 两个Piper同时放下盒子 {lift_height}m")
    piper_solver.DESCEND(delta_z=[lift_height, lift_height], agent_id=[0, 1])
    record_action("5.2 DESCEND - 双Piper放下盒子", ["piper-left", "piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 5.3 两个Piper松开盒子
    print("\n[5.3] RELEASE - 两个Piper同时松开盒子")
    piper_solver.RELEASE(agent_id=[0, 1])
    piper_gripper_states[0] = 1
    piper_gripper_states[1] = 1
    record_action("5.3 RELEASE - 双Piper松开盒子", ["piper-left", "piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # 5.4 两个Piper抬起离开
    print("\n[5.4] LIFT - 两个Piper同时抬起离开 0.1m")
    piper_solver.LIFT(delta_z=[0.1, 0.1], agent_id=[0, 1])
    record_action("5.4 LIFT - 双Piper抬起离开", ["piper-left", "piper-right"], piper_0, piper_1, franka, piper_gripper_states, franka_gripper_states)
    
    # ==================== 保存动作序列 ====================
    save_action_sequence("clean_box_action_sequence.json")
    
    # ==================== 完成 ====================
    print("\n" + "=" * 70)
    print("🎉 清洁盒子任务完成!")
    print("=" * 70)
    print("盒子已被清洁干净!")
    print("按 Ctrl+C 退出...")
    
    while True:
        env.render_human()


if __name__ == "__main__":
    main()
