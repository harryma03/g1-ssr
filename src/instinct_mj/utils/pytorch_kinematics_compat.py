"""Compatibility helpers for ``pytorch_kinematics`` with MuJoCo >= 3.16.

``pytorch_kinematics`` (0.7.6 is still the latest release) builds its MJCF
joint-type lookup table from :class:`mujoco.mjtJoint` enum members::

    JOINT_TYPE_MAP = {
        mujoco.mjtJoint.mjJNT_HINGE: "revolute",
        mujoco.mjtJoint.mjJNT_SLIDE: "prismatic",
    }

Since MuJoCo 3.16, ``MjModel.joint(...).type`` returns plain ``numpy.int32``
values, and ``mujoco.mjtJoint.mjJNT_HINGE == np.int32(3)`` is ``False`` (the
enum only compares equal to its own type). As a result every
``JOINT_TYPE_MAP[joint.type[0]]`` lookup raises ``KeyError: np.int32(3)`` while
building an MJCF chain. Re-keying the table with plain Python ``int`` keys keeps
the parser working: ``3 == np.int32(3)`` holds, so dict lookups succeed.

mjlab 1.6.0 pins ``mujoco~=3.16.0``, so this shim is needed for any InstinctMJ
task that builds a kinematic chain from the robot MJCF.
"""

from __future__ import annotations

import pytorch_kinematics.mjcf as _pk_mjcf


def patch_mjcf_joint_type_map() -> None:
    """Make the ``pytorch_kinematics`` MJCF joint-type map accept ``numpy`` keys.

    Idempotent, so it is safe to call before every ``pk.build_chain_from_mjcf``.
    """
    joint_type_map = getattr(_pk_mjcf, "JOINT_TYPE_MAP", None)
    if not joint_type_map:
        return
    if all(type(key) is int for key in joint_type_map):
        return
    _pk_mjcf.JOINT_TYPE_MAP = {int(key): value for key, value in joint_type_map.items()}
