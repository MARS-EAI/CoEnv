"""
双 Franka 堆叠立方体 Demo

动作流程：
1) 左臂（franka1）抓取左侧立方体A
2) 右臂（franka2）抓取右侧立方体B
3) 左臂将立方体A放到目标位置（桌面中心）
4) 右臂将立方体B堆叠到立方体A上方

说明：
- 机械臂初始位姿与其他 Demo 一致（由 config YAML 决定）
- 左/右的定义：panda-0 为左臂（franka1），panda-1 为右臂（franka2）
- 参考了 three_robots_stack_cube.py 的堆叠逻辑，简化为双臂版本
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym
import numpy as np
import json
from datetime import datetime

from tasks import *  # noqa: F401,F403 - 触发环境注册
from planner.motionplanner_openloop import PandaArmMotionPlanningSolver_OpenLoop


action_sequence = []


def record_action(action_name, robots_operated, franka1, franka2, franka_gripper_states):
    """记录当前时刻的动作和机器人状态（双Franka）"""
    franka1_qpos = franka1.robot.get_qpos()[0, :-2].cpu().numpy().tolist()
    franka2_qpos = franka2.robot.get_qpos()[0, :-2].cpu().numpy().tolist()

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


def save_action_sequence(filename="dual_franka_stack_cubes_action_sequence.json"):
    """保存动作序列到JSON文件"""
    output = {
        "task": "dual_franka_stack_cubes",
        "description": "双Franka堆叠立方体任务的动作序列（joint position 记录）",
        "robot_mapping": {
            "franka1": "panda-0 in sim (左臂)",
            "franka2": "panda-1 in sim (右臂)",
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


def _tcp_pos(agent) -> np.ndarray:
    return agent.tcp.pose.p[0].cpu().numpy()


def move_tcp_to(solver: PandaArmMotionPlanningSolver_OpenLoop, agent_id: int, target_pos: np.ndarray):
    cur = _tcp_pos(solver.env_agent[agent_id])
    d = target_pos - cur
    return solver.MOVE(delta_x=float(d[0]), delta_y=float(d[1]), delta_z=float(d[2]), agent_id=agent_id)


def main():
    print("=" * 70)
    print("🧊 双 Franka 堆叠立方体 Demo (原语控制)")
    print("=" * 70)

    env = gym.make(
        "DualFranka-rf",
        num_envs=1,
        obs_mode="state",
        control_mode="pd_joint_pos",
        render_mode="human",
        config="configs/table/dual_franka_stack_cubes.yaml",
    )

    obs, info = env.reset(seed=0)
    print("✓ 环境创建成功")

    agents = env.unwrapped.agent.agents
    # 约定：左=franka1(panda-0)，右=franka2(panda-1)
    franka1 = agents[0]  # 左
    franka2 = agents[1]  # 右
    left_id, right_id = 0, 1

    base_poses = [agent.robot.pose for agent in agents]
    solver = PandaArmMotionPlanningSolver_OpenLoop(
        env=env,
        debug=False,
        vis=True,
        base_pose=base_poses,
        visualize_target_grasp_pose=True,
        print_env_info=False,
        is_multi_agent=True,
    )
    print("✓ Motion Planner 初始化完成")

    # 夹爪状态（正数=开，负数=闭）
    franka_gripper_states = [1.0, 1.0]

    # 获取立方体
    cubeA = env.unwrapped.cubeA
    cubeB = env.unwrapped.cubeB
    cubeA_pos = cubeA.pose.p[0].cpu().numpy()
    cubeB_pos = cubeB.pose.p[0].cpu().numpy()
    
    print(f"立方体A位置: {cubeA_pos}")
    print(f"立方体B位置: {cubeB_pos}")
    print(f"franka1(左/panda-0) TCP: {_tcp_pos(franka1)}")
    print(f"franka2(右/panda-1) TCP: {_tcp_pos(franka2)}")

    # 记录初始状态
    record_action("初始状态", [], franka1, franka2, franka_gripper_states)

    input("按 Enter 开始执行堆叠序列...")

    # ========== 阶段1: 双臂打开夹爪 ==========
    print("\n[0] RELEASE - 双臂打开夹爪")
    solver.RELEASE(agent_id=[left_id, right_id])
    franka_gripper_states = [1.0, 1.0]
    record_action("0. RELEASE - 双臂打开夹爪", ["franka1", "franka2"], franka1, franka2, franka_gripper_states)

    # ========== 阶段2: 左臂抓取立方体A ==========
    # 立方体尺寸：5cm = 0.05m
    cube_size = 0.05  # 立方体实际边长

    print("\n[1] 左臂移动到立方体A上方")
    pre_grasp_A = cubeA_pos + np.array([0.0, 0.0, 0.2])
    move_tcp_to(solver, left_id, pre_grasp_A)
    pre_grasp_B = cubeB_pos + np.array([0.0, 0.0, 0.20])
    move_tcp_to(solver, right_id, pre_grasp_B)
    record_action("1. MOVE - 左臂到立方体A上方", ["franka1"], franka1, franka2, franka_gripper_states)

    print("\n[2] 左臂抓取前旋转（pitch +45度）")
    solver.ROTATE(delta_yaw=0.0, delta_pitch=np.pi/4, delta_roll=0.0, agent_id=left_id)
    solver.ROTATE(delta_yaw=0.0, delta_pitch=np.pi/4, delta_roll=0.0, agent_id=right_id)
    record_action("2. ROTATE - 左臂抓取前旋转45度", ["franka1"], franka1, franka2, franka_gripper_states)

    print("\n[3] 左臂下降到抓取位")
    grasp_A = cubeA_pos + np.array([0.0, 0.0, 0.0])
    move_tcp_to(solver, left_id, grasp_A)
    grasp_B = cubeB_pos + np.array([0.0, 0.0, 0.0])
    move_tcp_to(solver, right_id, grasp_B)
    record_action("3. MOVE - 左臂下降到抓取位", ["franka1"], franka1, franka2, franka_gripper_states)

    print("\n[4] 左臂夹紧立方体A")
    solver.GRASP(target_width=-1, agent_id=left_id)
    franka_gripper_states = [-1.0, franka_gripper_states[1]]
    solver.GRASP(target_width=-1, agent_id=right_id)
    franka_gripper_states = [franka_gripper_states[0], -1.0]
    record_action("4. GRASP - 左臂夹紧立方体A", ["franka1"], franka1, franka2, franka_gripper_states)

    print("\n[5] 左臂抬起立方体A")
    record_action("5. LIFT - 左臂抬起", ["franka1"], franka1, franka2, franka_gripper_states)

    # ========== 阶段4: 左臂放置立方体A到目标位置（桌面中心） ==========
    # 目标位置：桌面中心
    target_pos = np.array([0.0, 0.55, 0.05])  # 桌面中心位置
    
    print("\n[11] 左臂移动到目标位置上方")
    place_pre_A = target_pos + np.array([0.0, 0.0, 0.25])
    move_tcp_to(solver, left_id, place_pre_A)
    record_action("11. MOVE - 左臂到目标位置上方", ["franka1"], franka1, franka2, franka_gripper_states)

    print("\n[12] 左臂放下立方体A")
    place_A = target_pos + np.array([0.0, 0.0, 0])
    move_tcp_to(solver, left_id, place_A)
    record_action("12. MOVE - 左臂放下", ["franka1"], franka1, franka2, franka_gripper_states)

    print("\n[13] 左臂松开立方体A")
    solver.RELEASE(agent_id=left_id)
    franka_gripper_states = [1.0, franka_gripper_states[1]]
    record_action("13. RELEASE - 左臂松手", ["franka1"], franka1, franka2, franka_gripper_states)

    print("\n[14] 左臂撤离")
    solver.LIFT(delta_z=0.15, agent_id=left_id)
    record_action("14. LIFT - 左臂撤离", ["franka1"], franka1, franka2, franka_gripper_states)

    # 左臂回到安全位置（远离堆叠区域）
    print("\n[15] 左臂移动到安全位置")
    safe_pos_left = target_pos + np.array([0.3, 0.0, 0.30])
    move_tcp_to(solver, left_id, safe_pos_left)
    record_action("15. MOVE - 左臂到安全位置", ["franka1"], franka1, franka2, franka_gripper_states)

    # ========== 阶段5: 右臂堆叠立方体B到立方体A上方 ==========
    # 等待物理模拟稳定
    print("\n等待立方体A稳定...")
    for _ in range(20):
        env.render_human()
    
    # 获取立方体A的最新位置（放置后可能有轻微移动）
    cubeA_pos_updated = cubeA.pose.p[0].cpu().numpy()
    
    print("\n[16] 右臂移动到立方体A上方")
    # 堆叠位置：立方体A上方，留出一个立方体的高度加一点间隙
    stack_pre_B = cubeA_pos_updated + np.array([0.0, 0.0, cube_size + 0.25])
    move_tcp_to(solver, right_id, stack_pre_B)
    record_action("16. MOVE - 右臂到堆叠位置上方", ["franka2"], franka1, franka2, franka_gripper_states)

    print("\n[17] 右臂下降，将立方体B堆叠到A上")
    # 放置高度：立方体A高度 + 立方体B高度的一半 + 少许间隙
    stack_B = cubeA_pos_updated + np.array([0.0, 0.0, cube_size])
    move_tcp_to(solver, right_id, stack_B)
    record_action("17. MOVE - 右臂下降堆叠", ["franka2"], franka1, franka2, franka_gripper_states)

    print("\n[18] 右臂松开立方体B")
    solver.RELEASE(agent_id=right_id)
    franka_gripper_states = [franka_gripper_states[0], 1.0]
    record_action("18. RELEASE - 右臂松手", ["franka2"], franka1, franka2, franka_gripper_states)

    print("\n[19] 右臂撤离")
    solver.LIFT(delta_z=0.15, agent_id=right_id)
    record_action("19. LIFT - 右臂撤离", ["franka2"], franka1, franka2, franka_gripper_states)

    # 右臂回到安全位置
    print("\n[20] 右臂移动到安全位置")
    safe_pos_right = target_pos + np.array([-0.3, 0.0, 0.30])
    move_tcp_to(solver, right_id, safe_pos_right)
    record_action("20. MOVE - 右臂到安全位置", ["franka2"], franka1, franka2, franka_gripper_states)

    print("\n✓ 堆叠序列执行完成! 按 Ctrl+C 退出...")
    save_action_sequence("dual_franka_stack_cubes_action_sequence.json")
    
    while True:
        env.render_human()


if __name__ == "__main__":
    main()
