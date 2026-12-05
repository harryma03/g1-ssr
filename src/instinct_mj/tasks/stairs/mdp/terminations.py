

def pelvis_below_feet(env, min_clearance: float = 0.35):
    """Terminate when the pelvis is not clearly above the higher foot (a kneel / sit collapse).

    The stock terminations do not catch a robot that has sat down on its knees: the torso is still
    upright (no ``base_contact``), the tilt is small (no ``bad_orientation``) and the pelvis is nowhere
    near the absolute ``root_height`` floor (-2.0 m, kept lenient because the up-stairs spawn platform
    sits below z=0). Play observations showed exactly that posture (``robot.png``): kneeling on the flat
    ground and collecting ``is_alive`` forever. Standing gives ~0.65 m from the higher foot to the
    pelvis, kneeling ~0.25 m, so a 0.35 m threshold separates them without any terrain query (which is
    what makes it safe on every stair level / direction).
    """
    import torch

    robot = env.scene["robot"]
    names = list(robot.body_names)
    pelvis = names.index("pelvis")
    feet = [names.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    z = robot.data.body_link_pos_w[..., 2]
    clearance = z[:, pelvis] - torch.maximum(z[:, feet[0]], z[:, feet[1]])
    return clearance < float(min_clearance)
