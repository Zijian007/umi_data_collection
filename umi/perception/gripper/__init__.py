"""夹爪标签检测、夹爪开口映射与三维中心间距。"""

def default_tag_roi() -> tuple[int, int, int, int]:
    from umi.config import reconstruction

    return reconstruction.gripper_tag_detection_defaults()['roi_px']
