"""Six active RH56DFTP axes per hand; followers are native constraints."""

from env.robot_manager.inspire_contract import HAND_TARGET_LEAD_RAD
from env.robot_manager.robot_class.g1d_dexhands import DexHandLeft, DexHandRight


class InspireTargets:
    """RH56DFTP hand target policy (active limits inherited from DexHandTargets)."""

    hand_target_lead_rad = HAND_TARGET_LEAD_RAD


class InspireLeft(InspireTargets, DexHandLeft):
    pass


class InspireRight(InspireTargets, DexHandRight):
    pass
