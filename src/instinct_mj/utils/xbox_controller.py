"""Xbox controller teleop for ``instinct-play``.

Zero-dependency Linux joystick implementation: it opens ``/dev/input/js0`` and
decodes the fixed-size ``struct js_event`` records directly (no pygame / evdev /
hidapi needed). The controller is polled right before each environment step and
writes the resulting body-frame velocity command into the env's
``base_velocity`` command term, which is exactly what the policy observes.

Axis / button layout follows the standard Xbox One controller exposed by the
kernel (``xpad`` / ``xpadneo``):

====== =============================== ========================================
index  control                         polarity
====== =============================== ========================================
0      left stick X                    right +
1      left stick Y                    up -
2      left trigger                    release -1 -> pressed +1
3      right stick X                   right +
4      right stick Y                   up -
5      right trigger                   release -1 -> pressed +1
6, 7   D-pad X / Y                     -
0..3   A, B, X, Y buttons              -
4, 5   LB, RB buttons                  -
6, 7   Back, Start buttons             -
9, 10  left / right stick clicks       -
====== =============================== ========================================

Teleop mapping (body frame, matching the policy's ``velocity_commands`` obs):

- left stick Y -> vx (push up to walk forward)
- left stick X -> vy (push right to strafe right)
- right stick X -> yaw-rate (push right to turn right)
- hold **A** -> emergency stop (command forced to zero)
- press **X** -> reset the current env
- press **B** -> toggle pause (viewer modes only)

Run ``python -m instinct_mj.utils.xbox_controller`` to enter the calibration
probe mode and print live axis/button values.
"""

from __future__ import annotations

import os
import select
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from instinct_mj.rl import InstinctRlVecEnvWrapper

# Linux joystick event types (linux/joystick.h). The INIT bit is set on the
# initial state dump that the kernel emits right after opening the device.
_JS_EVENT_BUTTON = 0x01
_JS_EVENT_AXIS = 0x02
_JS_EVENT_INIT = 0x80

# struct js_event { __u32 time; __s16 value; __u8 type; __u8 number; }
_JS_EVENT_SIZE = struct.calcsize("IhBB")

# Axis indices that the teleop uses. Kept as module constants so the probe mode
# can reuse them for the on-screen calibration readout.
_AXIS_LS_X = 0
_AXIS_LS_Y = 1
_AXIS_RS_X = 3

_BTN_A = 0  # emergency stop (held)
_BTN_B = 1  # toggle pause (edge)
_BTN_X = 2  # reset env (edge)


@dataclass
class XboxControllerCfg:
    device: str = "/dev/input/js0"
    """Joystick device node. ``/dev/input/js0`` is usually the first controller."""

    deadzone: float = 0.08
    """Stick deadzone in normalized units (0..1). Values below it map to zero."""

    max_lin_x: float = 1.0
    """Maximum forward/backward linear velocity command (m/s)."""

    max_lin_y: float = 0.5
    """Maximum lateral linear velocity command (m/s)."""

    max_yaw: float = 1.0
    """Maximum yaw-rate command (rad/s)."""

    env_idx: int = 0
    """Environment index whose command the sticks override."""


class XboxController:
    """Poll the Xbox controller and inject its command into the RL env."""

    def __init__(self, cfg: XboxControllerCfg | None = None) -> None:
        self.cfg = cfg or XboxControllerCfg()
        self.axes: dict[int, float] = {}
        self.buttons: dict[int, bool] = {}
        self._prev_buttons: dict[int, bool] = {}
        self._reset_requested = False

        # Callbacks wired up by ``run_play`` depending on the viewer backend.
        self.on_reset: Callable[[], None] | None = None
        self.on_toggle_pause: Callable[[], None] | None = None

        self._open()

    def _open(self) -> None:
        try:
            self._fd = os.open(self.cfg.device, os.O_RDONLY | os.O_NONBLOCK)
        except OSError as exc:
            raise RuntimeError(
                f"Cannot open gamepad device {self.cfg.device}: {exc}. "
                "Is the controller connected? Use --gamepad-device to point at "
                "another node (e.g. /dev/input/js1)."
            ) from exc
        # Drain the initial state dump (all events carry the INIT bit).
        self.poll(timeout=0.2)

    # ------------------------------------------------------------------ I/O --

    def poll(self, timeout: float = 0.0) -> None:
        """Read all pending joystick events, up to *timeout* seconds of waiting."""
        while True:
            ready, _, _ = select.select([self._fd], [], [], timeout)
            if not ready:
                return
            try:
                data = os.read(self._fd, _JS_EVENT_SIZE)
            except (BlockingIOError, InterruptedError):
                return
            if len(data) < _JS_EVENT_SIZE:
                return
            _ts, value, etype, number = struct.unpack("IhBB", data[:_JS_EVENT_SIZE])
            if etype & _JS_EVENT_AXIS:
                self.axes[int(number)] = value / 32767.0
            if etype & _JS_EVENT_BUTTON:
                self.buttons[int(number)] = bool(value)

    def update(self) -> None:
        """Poll the device and fire edge-triggered button callbacks."""
        self.poll(timeout=0.0)
        if self._button_pressed(_BTN_X):
            self._reset_requested = True
            if self.on_reset is not None:
                self.on_reset()
        if self._button_pressed(_BTN_B) and self.on_toggle_pause is not None:
            self.on_toggle_pause()
        self._prev_buttons = dict(self.buttons)

    def consume_reset_request(self) -> bool:
        """Return and clear the pending reset request (used by headless rollout)."""
        requested = self._reset_requested
        self._reset_requested = False
        return requested

    # ------------------------------------------------------------- readings --

    def _axis(self, number: int) -> float:
        value = self.axes.get(number, 0.0)
        dz = self.cfg.deadzone
        if abs(value) < dz:
            return 0.0
        # Re-normalize outside the deadzone so full deflection still hits +-1.
        if value > 0.0:
            return (value - dz) / (1.0 - dz)
        return (value + dz) / (1.0 - dz)

    def _button(self, number: int) -> bool:
        return self.buttons.get(number, False)

    def _button_pressed(self, number: int) -> bool:
        return self._button(number) and not self._prev_buttons.get(number, False)

    def command_vector(self) -> tuple[float, float, float]:
        """Body-frame ``(vx, vy, yaw_rate)`` command from the current sticks.

        Holding A forces an emergency stop (zero command).
        """
        if self._button(_BTN_A):
            return (0.0, 0.0, 0.0)
        vx = -self._axis(_AXIS_LS_Y) * self.cfg.max_lin_x
        vy = self._axis(_AXIS_LS_X) * self.cfg.max_lin_y
        yaw = -self._axis(_AXIS_RS_X) * self.cfg.max_yaw
        return (vx, vy, yaw)

    def apply_to_env(self, env: InstinctRlVecEnvWrapper) -> None:
        """Write the stick command into env ``cfg.env_idx``'s ``base_velocity`` term.

        A teleop term (``TeleopVelocityCommand``) is driven through
        ``set_teleop_command``, which re-publishes the sticks after every
        ``command_manager.compute()``. Plain command terms (e.g. the parkour play
        task's ``PoseVelocityCommand``) get their buffer written directly, which only
        lasts until the next ``compute()`` recomputes it from the pose error.

        Also pins the term's resampling timer so ``command.compute()`` inside
        ``env.step()`` does not resample the command on its next tick.
        """
        unwrapped = env.unwrapped
        command_manager = getattr(unwrapped, "command_manager", None)
        if command_manager is None:
            return
        try:
            term = command_manager.get_term("base_velocity")
        except KeyError:
            return
        if term is None:
            return

        vx, vy, yaw = self.command_vector()
        idx = self.cfg.env_idx
        publish = getattr(term, "set_teleop_command", None)
        if callable(publish):
            publish(idx, vx, vy, yaw)
        else:
            command = command_manager.get_command("base_velocity")
            if command is None:
                return
            command[idx, 0] = vx
            command[idx, 1] = vy
            command[idx, 2] = yaw

        time_left = getattr(term, "time_left", None)
        if time_left is not None:
            time_left[idx] = 1e9  # never resample this env while teleop is active

    def close(self) -> None:
        try:
            os.close(self._fd)
        except OSError:
            pass


def _probe(cfg: XboxControllerCfg) -> None:
    """Live calibration readout: print every axis and button as it changes."""
    pad = XboxController(cfg)
    print(f"Probing {cfg.device} ... move the sticks / press buttons, Ctrl+C to quit.")
    last = ""
    try:
        while True:
            pad.poll(timeout=0.05)
            axes = "  ".join(
                f"axis{i}={pad.axes.get(i, 0.0):+.3f}" for i in sorted(pad.axes)
            )
            buttons = "  ".join(
                f"btn{i}={1 if pad.buttons.get(i, False) else 0}" for i in sorted(pad.buttons)
            )
            vx, vy, yaw = pad.command_vector()
            line = f"\r{vx=:+.3f} {vy=:+.3f} {yaw=:+.3f} | {axes} | {buttons}"
            if line != last:
                print(line, end="", flush=True)
                last = line
            time.sleep(0.02)
    except KeyboardInterrupt:
        print("\nbye.")
    finally:
        pad.close()


def main() -> None:
    _probe(XboxControllerCfg())


if __name__ == "__main__":
    main()

