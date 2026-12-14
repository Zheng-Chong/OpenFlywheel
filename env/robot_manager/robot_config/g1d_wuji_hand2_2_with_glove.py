from env.robot_manager.robot_config._g1d_common import native_contact_links
from env.robot_manager.robot_config._g1d_dexhands import get_config

NATIVE_CONTACT_LINKS = native_contact_links("g1d_wuji_hand2_2_with_glove")


def get_robot_config():
    return get_config("g1d_wuji_hand2_2_with_glove")
