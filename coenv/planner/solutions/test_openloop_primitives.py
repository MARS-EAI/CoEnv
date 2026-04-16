import numpy as np
import sapien
import time

from tasks import PlaceCubeInCupEnv
from planner.motionplanner_openloop import PandaArmMotionPlanningSolver_OpenLoop

def solve(env: PlaceCubeInCupEnv, seed=None, debug=False, vis=False):
    """
    测试所有开环原语的solution文件
    Tests all open-loop primitives: PUSH, LIFT, DESCEND, GRASP, RELEASE, ROTATE, MOVE
    """
    env.reset(seed=seed)
    planner = PandaArmMotionPlanningSolver_OpenLoop(
        env,
        debug=debug,
        vis=vis,
        base_pose=[agent.robot.pose for agent in env.agent.agents],
        visualize_target_grasp_pose=vis,
        print_env_info=False,
        is_multi_agent=True
    )
    
    env = env.unwrapped
    
    print("=" * 60)
    print("开始测试所有开环原语 (Starting to test all open-loop primitives)")
    print("=" * 60)
    
    # 测试1: PUSH - 水平移动末端执行器
    print("\n[测试1] PUSH: 水平移动末端执行器 (水平向右移动0.1m)")
    result = planner.PUSH(0.3, 0.0, agent_id=[0])
    if result and result[0]:
        print("✓ PUSH 测试成功")
    else:
        print("✗ PUSH 测试失败")
    time.sleep(1)
    
    print("\n[测试1.2] PUSH: 多个agent同时水平移动")
    result = planner.PUSH([0.05, -0.05], [0.05, -0.05], agent_id=[0, 1])
    if result and result[0]:
        print("✓ PUSH (多agent) 测试成功")
    else:
        print("✗ PUSH (多agent) 测试失败")
    time.sleep(1)
    
    # 测试2: LIFT - 向上移动
    print("\n[测试2] LIFT: 向上移动末端执行器 (向上移动0.1m)")
    result = planner.LIFT(0.1, agent_id=[0])
    if result and result[0]:
        print("✓ LIFT 测试成功")
    else:
        print("✗ LIFT 测试失败")
    time.sleep(1)
    
    print("\n[测试2.2] LIFT: 多个agent同时向上移动")
    result = planner.LIFT([0.08, 0.08], agent_id=[0, 1])
    if result and result[0]:
        print("✓ LIFT (多agent) 测试成功")
    else:
        print("✗ LIFT (多agent) 测试失败")
    time.sleep(1)
    
    # 测试3: DESCEND - 向下移动
    print("\n[测试3] DESCEND: 向下移动末端执行器 (向下移动0.1m)")
    result = planner.DESCEND(0.1, agent_id=[0])
    if result and result[0]:
        print("✓ DESCEND 测试成功")
    else:
        print("✗ DESCEND 测试失败")
    time.sleep(1)
    
    print("\n[测试3.2] DESCEND: 多个agent同时向下移动")
    result = planner.DESCEND([0.08, 0.08], agent_id=[0, 1])
    if result and result[0]:
        print("✓ DESCEND (多agent) 测试成功")
    else:
        print("✗ DESCEND (多agent) 测试失败")
    time.sleep(1)
    
    # 测试4: MOVE - 综合移动
    print("\n[测试4] MOVE: 综合移动 (x: 0.05, y: 0.05, z: 0.05)")
    result = planner.MOVE(0.05, 0.05, 0.05, agent_id=[0])
    if result and result[0]:
        print("✓ MOVE 测试成功")
    else:
        print("✗ MOVE 测试失败")
    time.sleep(1)
    
    print("\n[测试4.2] MOVE: 多个agent综合移动")
    result = planner.MOVE([0.03, -0.03], [0.03, -0.03], [0.03, 0.03], agent_id=[0, 1])
    if result and result[0]:
        print("✓ MOVE (多agent) 测试成功")
    else:
        print("✗ MOVE (多agent) 测试失败")
    time.sleep(1)
    
    # 测试5: ROTATE - 旋转yaw角度
    print("\n[测试5] ROTATE: 旋转末端执行器 (yaw: π/6 ≈ 30度)")
    result = planner.ROTATE(np.pi / 6, agent_id=[0])
    if result and result[0]:
        print("✓ ROTATE 测试成功")
    else:
        print("✗ ROTATE 测试失败")
    time.sleep(1)
    
    print("\n[测试5.2] ROTATE: 多个agent同时旋转")
    result = planner.ROTATE([np.pi / 12, -np.pi / 12], agent_id=[0, 1])
    if result and result[0]:
        print("✓ ROTATE (多agent) 测试成功")
    else:
        print("✗ ROTATE (多agent) 测试失败")
    time.sleep(1)
    
    # 测试6: GRASP - 控制夹爪宽度
    print("\n[测试6] GRASP: 控制夹爪宽度 (目标宽度: 0.5, 即半开)")
    result = planner.GRASP(0.5, agent_id=[0], steps=10)
    if result and result[0] is not None:
        print("✓ GRASP 测试成功")
    else:
        print("✗ GRASP 测试失败或已到达目标")
    time.sleep(1)
    
    print("\n[测试6.2] GRASP: 多个agent同时控制夹爪 (关闭夹爪)")
    result = planner.GRASP([-0.8, -0.8], agent_id=[0, 1], steps=10)
    if result and result[0] is not None:
        print("✓ GRASP (多agent) 测试成功")
    else:
        print("✗ GRASP (多agent) 测试失败或已到达目标")
    time.sleep(1)
    
    # 测试7: RELEASE - 完全打开夹爪
    print("\n[测试7] RELEASE: 完全打开夹爪 (单个agent)")
    result = planner.RELEASE(agent_id=[0])
    if result and result[0] is not None:
        print("✓ RELEASE 测试成功")
    else:
        print("✗ RELEASE 测试失败")
    time.sleep(1)
    
    print("\n[测试7.2] RELEASE: 多个agent同时打开夹爪")
    result = planner.RELEASE(agent_id=[0, 1])
    if result and result[0] is not None:
        print("✓ RELEASE (多agent) 测试成功")
    else:
        print("✗ RELEASE (多agent) 测试失败")
    time.sleep(1)
    
    # 测试8: 组合测试 - 先打开夹爪，然后移动，再关闭夹爪
    print("\n[测试8] 组合测试: 打开夹爪 -> 移动 -> 关闭夹爪")
    planner.RELEASE(agent_id=[0])
    planner.MOVE(0.1, 0.0, 0.1, agent_id=[0])
    planner.GRASP(-0.5, agent_id=[0], steps=10)
    print("✓ 组合测试完成")
    time.sleep(1)
    
    # 测试9: 多个agent不同操作的组合测试
    print("\n[测试9] 多agent组合测试: agent0上升，agent1下降，然后同时水平移动")
    planner.LIFT(0.1, agent_id=[0])
    planner.DESCEND(0.1, agent_id=[1])
    planner.PUSH([0.05, -0.05], [0.0, 0.0], agent_id=[0, 1])
    print("✓ 多agent组合测试完成")
    time.sleep(1)
    
    print("\n" + "=" * 60)
    print("所有开环原语测试完成！(All open-loop primitive tests completed!)")
    print("=" * 60)
    
    planner.close()
    
    # 返回最后一次操作的结果
    return result if result else (None, None, None, None, None)

