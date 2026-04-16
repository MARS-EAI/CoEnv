"""
Custom Panda Robot Agent with increased joint stiffness/damping
to prevent the arm from drooping under gravity.
"""
from mani_skill.agents.robots.panda.panda import Panda as _BuiltinPanda
from mani_skill.agents.registration import register_agent


@register_agent(override=True)
class Panda(_BuiltinPanda):
    uid = "panda"

    arm_stiffness = 1e5      # 增大刚度（原1e3），防止关节下垂
    arm_damping = 2e4         # 增大阻尼（原1e2），抑制振荡
    arm_force_limit = 10000    # 增大力矩限制（原100），确保关节有足够力气

    gripper_stiffness = 1e4   # 增大夹爪刚度（原1e3）
    gripper_damping = 2e3     # 增大夹爪阻尼（原1e2）
    gripper_force_limit = 1000  # 增大夹爪力限制（原100）
