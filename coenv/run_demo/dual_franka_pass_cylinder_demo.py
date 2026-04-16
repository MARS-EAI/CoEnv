"""
双 Franka 传递量筒 Demo

动作流程（简化版，按你的描述）：
1) 左臂抓量筒上部
2) 左臂旋转 + 移动到交接位
3) 右臂到交接位抓住量筒
4) 左臂松手并撤离
5) 右臂带回并放下

说明：
- 机械臂初始位姿与抓足球 Demo 一致（由 config YAML 决定）
- 左/右的定义（按你的口径修正）：panda-0 为左臂，panda-1 为右臂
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


def save_action_sequence(filename="dual_franka_pass_cylinder_action_sequence.json"):
    """保存动作序列到JSON文件"""
    output = {
        "task": "dual_franka_pass_cylinder",
        "description": "双Franka传递量筒任务的动作序列（joint position 记录）",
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
    print("🧪 双 Franka 传递量筒 Demo (原语控制)")
    print("=" * 70)

    env = gym.make(
        "DualFranka-rf",
        num_envs=1,
        obs_mode="state",
        control_mode="pd_joint_pos",
        render_mode="human",
        config="configs/table/dual_franka_pass_cylinder.yaml",
    )

    obs, info = env.reset(seed=0)
    print("✓ 环境创建成功")

    agents = env.unwrapped.agent.agents
    # 约定（按你的左右口径）：左=franka1(panda-0)，右=franka2(panda-1)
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

    # 夹爪状态（与 dual_franka_grasp_ball_demo.py 同风格，用正负表示开合）
    franka_gripper_states = [1.0, 1.0]

    # 获取量筒
    cylinder = env.unwrapped.cylinder
    cyl_pos = cylinder.pose.p[0].cpu().numpy()
    print(f"量筒位置: {cyl_pos}")
    print(f"franka1(左/panda-0) TCP: {_tcp_pos(franka1)}")
    print(f"franka2(右/panda-1) TCP: {_tcp_pos(franka2)}")

    # 记录初始状态
    record_action("初始状态", [], franka1, franka2, franka_gripper_states)

    input("按 Enter 开始执行传递序列...")

    # 0) 双臂打开夹爪
    print("\n[0] RELEASE - 双臂打开夹爪")
    solver.RELEASE(agent_id=[right_id, left_id])
    franka_gripper_states = [1.0, 1.0]
    record_action("0. RELEASE - 双臂打开夹爪", ["franka1", "franka2"], franka1, franka2, franka_gripper_states)

    # 1) 左臂到量筒上方（抓上部）
    # 这些 offset 是经验值；如果量筒尺度不同，可在 YAML 里调整 scale，或改这里偏移
    # 左臂在 panda-0（在抓足球配置里 x>0），因此从 +x 侧接近
    # (1) 左臂稍微“下去一点点”：降低抓取位 z
    pre_grasp_left = cyl_pos + np.array([0.00, 0.015, 0.28])
    grasp_left = cyl_pos + np.array([+0.00, 0.015, 0.10])

    print("\n[1] 左臂移动到量筒上方")
    move_tcp_to(solver, left_id, pre_grasp_left)
    record_action("1. MOVE - 左臂到量筒上方", ["franka1"], franka1, franka2, franka_gripper_states)

    print("\n[2] 左臂抓取前预旋转（delta_pitch=+45deg）")
    solver.ROTATE(delta_yaw=0.0, delta_pitch=-np.pi / 8, delta_roll=0.0, agent_id=left_id)
    record_action("2. ROTATE - 左臂抓取前预旋转", ["franka1"], franka1, franka2, franka_gripper_states)

    print("\n[3] 左臂下降到抓取位")
    move_tcp_to(solver, left_id, grasp_left)
    record_action("3. MOVE - 左臂下降到抓取位", ["franka1"], franka1, franka2, franka_gripper_states)

    print("\n[4] 左臂夹紧量筒（GRASP=-1 为全闭）")
    solver.GRASP(target_width=-1, agent_id=left_id)
    franka_gripper_states = [-1.0, franka_gripper_states[1]]
    record_action("4. GRASP - 左臂夹紧量筒", ["franka1"], franka1, franka2, franka_gripper_states)

    print("\n[5] 左臂抬起")
    solver.LIFT(delta_z=0.10, agent_id=left_id)
    record_action("5. LIFT - 左臂抬起", ["franka1"], franka1, franka2, franka_gripper_states)

    # 2) 左臂旋转到右臂更好抓的姿态
    print("\n[6] 左臂旋转（用于交接姿态）")
    solver.ROTATE(delta_yaw=+np.pi / 2, delta_pitch=0, delta_roll=0, agent_id=left_id)
    record_action("6. ROTATE - 左臂交接姿态", ["franka1"], franka1, franka2, franka_gripper_states)

    # 3) 左臂移动到交接位（偏向右侧）
    # 右臂是 panda-1（在抓足球配置里 x<0），交接位略偏向 -x（靠右臂）
    # (2) 左臂稍微往右臂多走一点：把交接位再往 -x 偏一些
    handoff_pos = cyl_pos + np.array([-0.60, 0, 0.32])
    print("\n[7] 左臂移动到交接位")
    move_tcp_to(solver, left_id, handoff_pos)
    record_action("7. MOVE - 左臂移动到交接位", ["franka1"], franka1, franka2, franka_gripper_states)

    # 4) 右臂到交接位抓取
    # 右臂从 -x 侧接近交接位
    pre_grasp_right = handoff_pos + np.array([-0.12, -0.03, 0.05])
    grasp_right = handoff_pos + np.array([-0.02, -0.03, -0.15])

    # (3) 右臂旋转方向修改：侧着过去再抓（这里用 roll 侧转，若不对可改成 yaw/pitch）
    print("\n[8] 右臂侧转到更易抓取的姿态")
    solver.ROTATE(delta_yaw=-np.pi / 2, delta_pitch=0.0, delta_roll=0, agent_id=right_id)
    solver.ROTATE(delta_yaw=0, delta_pitch=-np.pi / 8, delta_roll=0, agent_id=right_id)
    record_action("8. ROTATE - 右臂侧转对准抓取", ["franka2"], franka1, franka2, franka_gripper_states)

    print("\n[9] 右臂移动到交接位上方")
    move_tcp_to(solver, right_id, pre_grasp_right)
    record_action("9. MOVE - 右臂到交接位上方", ["franka2"], franka1, franka2, franka_gripper_states)

    print("\n[10] 右臂下降到抓取位")
    move_tcp_to(solver, right_id, grasp_right)
    record_action("10. MOVE - 右臂下降到抓取位", ["franka2"], franka1, franka2, franka_gripper_states)

    print("\n[11] 右臂夹紧量筒")
    solver.GRASP(target_width=-1, agent_id=right_id)
    franka_gripper_states = [franka_gripper_states[0], -1.0]
    record_action("11. GRASP - 右臂夹紧量筒", ["franka2"], franka1, franka2, franka_gripper_states)

    print("\n[11-2] 右臂夹紧量筒")
    solver.GRASP(target_width=-1, agent_id=right_id)
    franka_gripper_states = [franka_gripper_states[0], -1.0]
    record_action("11. GRASP - 右臂夹紧量筒", ["franka2"], franka1, franka2, franka_gripper_states)

    # 5) 左臂松手并撤离
    print("\n[12] 左臂松手")
    solver.RELEASE(agent_id=left_id)
    franka_gripper_states = [1.0, franka_gripper_states[1]]
    record_action("12. RELEASE - 左臂松手", ["franka1"], franka1, franka2, franka_gripper_states)

    left_retreat = pre_grasp_left + np.array([-0.05, 0.00, 0.10])
    print("\n[13] 左臂撤离到安全位")
    move_tcp_to(solver, left_id, left_retreat)
    record_action("13. MOVE - 左臂撤离", ["franka1"], franka1, franka2, franka_gripper_states)

    # 6) 右臂带回并放下
    print("\n[14] 右臂抬起")
    solver.LIFT(delta_z=0.05, agent_id=right_id)
    record_action("14. LIFT - 右臂抬起", ["franka2"], franka1, franka2, franka_gripper_states)

    # 放置在右臂一侧（-x）
    place_pre = cyl_pos + np.array([-0.9, 0.05, 0.30])
    place_down = cyl_pos + np.array([-0.9, 0.05, -0.01])

    print("\n[15] 右臂带回到放置上方")
    move_tcp_to(solver, right_id, place_pre)
    record_action("15. MOVE - 右臂带回到放置上方", ["franka2"], franka1, franka2, franka_gripper_states)

    print("\n[16] 右臂放下")
    move_tcp_to(solver, right_id, place_down)
    record_action("16. MOVE - 右臂放下", ["franka2"], franka1, franka2, franka_gripper_states)

    print("\n[17] 右臂松手")
    solver.RELEASE(agent_id=right_id)
    franka_gripper_states = [franka_gripper_states[0], 1.0]
    record_action("17. RELEASE - 右臂松手", ["franka2"], franka1, franka2, franka_gripper_states)

    print("\n[18] 右臂抬起撤离")
    solver.LIFT(delta_z=0.10, agent_id=right_id)
    record_action("18. LIFT - 右臂撤离", ["franka2"], franka1, franka2, franka_gripper_states)

    print("\n✓ 传递序列执行完成! 按 Ctrl+C 退出...")
    save_action_sequence("dual_franka_pass_cylinder_action_sequence.json")
    while True:
        env.render_human()


if __name__ == "__main__":
    main()

