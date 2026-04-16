"""
双 Franka 协同夹取 Demo
两个机器人从左右两侧夹取中间的物体并抬起

使用原语序列控制
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym
import numpy as np
import json
from datetime import datetime
from tasks import *
from planner.motionplanner_openloop import PandaArmMotionPlanningSolver_OpenLoop


action_sequence = []


def record_action(action_name, robots_operated, franka1, franka2, franka_gripper_states):
    """记录当前时刻的动作和机器人状态（双Franka）"""
    franka1_qpos = franka1.robot.get_qpos()[0, :-2].cpu().numpy().tolist()
    franka2_qpos = franka2.robot.get_qpos()[0, :-2].cpu().numpy().tolist()

    # 统一用 1/-1 表达夹爪开合（与 clean_box_demo.py 保持一致）
    franka1_gripper = 1 if franka_gripper_states[0] > 0 else -1
    franka2_gripper = 1 if franka_gripper_states[1] > 0 else -1

    record = {
        "step": len(action_sequence),
        "action": action_name,
        "robots_operated": robots_operated,
        "timestamp": datetime.now().isoformat(),
        "robot_states": {
            "franka1": {
                "joint_position": franka1_qpos,
                "gripper_state": franka1_gripper,
            },
            "franka2": {
                "joint_position": franka2_qpos,
                "gripper_state": franka2_gripper,
            },
        },
    }
    action_sequence.append(record)
    print(f"    [记录] Step {record['step']}: {action_name}")


def save_action_sequence(filename="dual_franka_grasp_ball_action_sequence.json"):
    """保存动作序列到JSON文件"""
    output = {
        "task": "dual_franka_grasp_ball",
        "description": "双Franka协同夹取球任务的动作序列",
        "robot_mapping": {
            "franka1": "panda-0 in sim",
            "franka2": "panda-1 in sim",
        },
        "gripper_state_meaning": {
            "1": "开 (open)",
            "-1": "闭 (closed)",
        },
        "total_steps": len(action_sequence),
        "sequence": action_sequence,
    }

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n✓ 动作序列已保存到: {filename}")
    print(f"  共 {len(action_sequence)} 步")


def main():
    print("=" * 60)
    print("双 Franka 协同夹取 Demo (原语控制)")
    print("=" * 60)
    
    # 创建环境
    env = gym.make(
        "DualFranka-rf",
        num_envs=1,
        obs_mode="state",
        control_mode="pd_joint_pos",
        render_mode="human",
        config="configs/table/dual_franka_grasp_ball.yaml",
    )
    
    obs, info = env.reset(seed=0)
    print("环境创建成功")
    
    # 获取机器人基座位姿
    agents = env.unwrapped.agent.agents
    franka1 = agents[0]
    franka2 = agents[1]
    base_poses = [agent.robot.pose for agent in agents]
    
    # 夹爪状态（与 clean_box_demo.py 同风格，用正负表示开合）
    franka_gripper_states = [1.0, 1.0]

    # 初始化 Motion Planner (多Agent模式)
    solver = PandaArmMotionPlanningSolver_OpenLoop(
        env=env,
        debug=False,
        vis=True,
        base_pose=base_poses,
        visualize_target_grasp_pose=True,
        print_env_info=False,
        is_multi_agent=True,
    )
    
    print("Motion Planner 初始化完成")

    # 记录初始状态
    record_action("初始状态", [], franka1, franka2, franka_gripper_states)
    
    # 获取球的位置
    ball = env.unwrapped.ball
    ball_pos = ball.pose.p[0].cpu().numpy()
    print(f"球的位置: {ball_pos}")
    
    # 获取两个机器人 TCP 当前位置
    tcp_0 = agents[0].tcp.pose.p[0].cpu().numpy()
    tcp_1 = agents[1].tcp.pose.p[0].cpu().numpy()
    print(f"Panda-0 TCP: {tcp_0}")
    print(f"Panda-1 TCP: {tcp_1}")
    
    # 计算预位置目标（球的左右两侧，距离球心 0.15m）
    target_0 = np.array([ball_pos[0] + 0.18, ball_pos[1] + 0.02, ball_pos[2]])
    target_1 = np.array([ball_pos[0] - 0.18, ball_pos[1] + 0.02, ball_pos[2]])
    
    # 计算相对位移
    delta_0 = target_0 - tcp_0
    delta_1 = target_1 - tcp_1
    
    print(f"Panda-0 需移动: {delta_0}")
    print(f"Panda-1 需移动: {delta_1}")
    
    input("按 Enter 开始执行原语序列...")
    
    # ==================== 原语序列 ====================
    
    # 原语1: RELEASE - 打开夹爪
    print("\n[原语1] RELEASE(agent_id=[0, 1])")
    solver.RELEASE(agent_id=[0, 1])
    franka_gripper_states = [1.0, 1.0]
    record_action("1. RELEASE - 双Franka打开夹爪", ["franka1", "franka2"], franka1, franka2, franka_gripper_states)
    
    # 原语2: ROTATE - 旋转
    print("\n[原语2] ROTATE(delta_yaw=[np.pi/2, -np.pi/2], agent_id=[0, 1])")
    solver.ROTATE(delta_yaw=[np.pi/2, -np.pi/2], delta_pitch=[np.pi/8, np.pi/8], delta_roll=[0, 0], agent_id=[0, 1])
    record_action("2. ROTATE - 双Franka旋转", ["franka1", "franka2"], franka1, franka2, franka_gripper_states)
     
    # 原语3: MOVE - 移动到预位置
    print(f"\n[原语3] MOVE(dx=[{delta_0[0]:.3f}, {delta_1[0]:.3f}], "
          f"dy=[{delta_0[1]:.3f}, {delta_1[1]:.3f}], "
          f"dz=[{delta_0[2]:.3f}, {delta_1[2]:.3f}], agent_id=[0, 1])")
    solver.MOVE(
        delta_x=[delta_0[0], delta_1[0]],
        delta_y=[delta_0[1], delta_1[1]],
        delta_z=[delta_0[2], delta_1[2]],
        agent_id=[0, 1]
    )
    record_action("3. MOVE - 双Franka移动到预位置", ["franka1", "franka2"], franka1, franka2, franka_gripper_states)
    
    # 原语4: MOVE - 水平逼近球
    print("\n[原语4] MOVE(dx=[-0.10, 0.10], dy=[0, 0], dz=[0, 0], agent_id=[0, 1])")
    solver.MOVE(delta_x=[-0.06, 0.06], delta_y=[0, 0], delta_z=[0, 0], agent_id=[0, 1])
    record_action("4. MOVE - 双Franka水平逼近球", ["franka1", "franka2"], franka1, franka2, franka_gripper_states)
    
    # 原语5: GRASP - 夹紧 (可选)
    # print("\n[原语4] GRASP(target_width=-1, agent_id=[0, 1])")
    # solver.GRASP(target_width=-1, agent_id=[0, 1])
    # franka_gripper_states = [-1.0, -1.0]
    # record_action("5. GRASP - 双Franka夹紧", ["franka1", "franka2"], franka1, franka2, franka_gripper_states)
    
    # 原语6: LIFT - 抬起
    print("\n[原语6] LIFT(dz=0.2, agent_id=[0, 1])")
    solver.LIFT(delta_z=0.2, agent_id=[0, 1])
    record_action("6. LIFT - 双Franka抬起", ["franka1", "franka2"], franka1, franka2, franka_gripper_states)
    
    # ==================== 序列完成 ====================
    
    print("\n原语序列执行完成!")
    save_action_sequence("dual_franka_grasp_ball_action_sequence.json")
    print("按 Ctrl+C 退出...")
    
    while True:
        env.render_human()


if __name__ == "__main__":
    main()
