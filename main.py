#!/usr/bin/env python3
"""
TERRA INCOGNITA  -  IPSC IT Fest 2026  -  autonomous mapping robot
Single-file controller for a Raspberry Pi 4 robot (Rev C harness): TB6612FNG driver,
2 x CHN203 DC gear-motors with built-in quadrature encoders, 3 x HC-SR04 ultrasonic
sensors (front one replaces the Rev C VL53L0X ToF), 1 start button.

    python terra_incognita.py                  menu (competition / mapping / calibration / checks)
    python terra_incognita.py --competition    wait for start button, run, freeze + show map
    python terra_incognita.py --self-test      simulator test on random legal arenas (any computer)
    python terra_incognita.py --self-test --general   simulator test of menu 2 in random rooms
    sudo <venv>/bin/python terra_incognita.py --install-service   competition mode at boot

SLAM METHOD (summary - full text in README.md)
  * Localisation: wheel-encoder odometry (differential drive) corrected by
    landmark observations of the arena's axis-aligned walls:
      - side sonar range to a followed outer wall  -> perpendicular position
      - side sonar range trend along a wall        -> heading (Manhattan constraint)
      - front sonar range to an outer end wall     -> along-track position,
        with retro-correction of earlier observations (loop-closure style)
        and online wheel-scale estimation.
  * Start look: 90 deg pivot left + front sonar tells which side the start wall
    is REALLY on; wall on the left -> the whole run is mirrored (left-hand rule).
  * Navigation: right-hand wall following of the outer boundary (reactive,
    does not depend on the pose estimate), one counter-clockwise lap, then a
    sensor-referenced stop on the start X.
  * Mapping: every sonar ping is stored with its pose.  Free space is
    ray-traced; echoes are grouped into straight "face runs" whose beam
    spread is removed; the 30x30 binary map is the inner square (faces
    measured from corridor widths) plus 4x1 obstacles selected from the
    legal attachment positions by evidence (hits vs free space vs the
    robot's own swept path).  No arena layout or obstacle position is stored.

MOTOR CONTROL: no command is ever too small to execute (minimum wheel speed,
floor dead-band PWM, start kick, automatic stall boost), speed changes are
ramped, and a supervisor forces an escalating recovery if the robot ever
stops getting / executing motor commands before the run is over.

GENERAL MAPPING (menu 2): frontier exploration of any room from any start
pose - wall direction + pivot skid from one turn on the spot, axis-parallel
legs, occupancy grid, BFS planning, scan-to-map localisation, return to start.

Only numpy (+ matplotlib for PNG/screen output) are required.  GPIO uses the
pigpio daemon when it is running (precise echo timing, no lost encoder
edges) and falls back to RPi.GPIO otherwise.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field, fields, replace as dc_replace
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

VERSION = "2026.12-final-r9"
HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "terra_config.json"            # robot geometry / tuning (optional)
CALIBRATION_PATH = HERE / "motor_calibration.json"  # written by calibration (old format kept)
OUT_DIR = HERE / "maps"
LOCK_PATH = Path("/tmp/terra_incognita.lock")
SERVICE_PATH = Path("/etc/systemd/system/terra.service")


# =============================================================================
# 1. CONFIGURATION
# =============================================================================
# Pin numbers are BCM and are FIXED to the Rev C harness of this robot.
MOTOR_PINS = {                      # TB6612FNG: channel A = LEFT, channel B = RIGHT
    "left": {"pwm": 12, "in1": 5, "in2": 6},
    "right": {"pwm": 13, "in1": 16, "in2": 20},
}
STBY_PIN = 21
# Encoder plugs as wired on the competition robot (checked with motor_test.py):
# the LEFT wheel encoder is on BCM4/25, the RIGHT wheel encoder on BCM19/26.
# Every run also re-checks this automatically (HardwareRobot.verify_encoders).
ENCODER_PINS = {"left": (4, 25), "right": (19, 26)}     # RAW pairs (A, B)
# Front HC-SR04 replaces the Rev C VL53L0X ToF: TRIG BCM23 (pin 16), ECHO BCM18 (pin 12)
# through its own 2.2k/3.3k divider.  Side sensors use the field-confirmed mapping of
# the previous program (the physical LEFT module is on the Rev C "right" pair and vice
# versa).  If your robot disagrees, the start-pose check swaps them automatically and
# calibration (menu 4 -> c) can store the swap permanently.
SONAR_PINS = {
    "front": {"trig": 23, "echo": 18},
    "left": {"trig": 22, "echo": 24},
    "right": {"trig": 17, "echo": 27},
}
START_BUTTON_PIN = 7      # BCM7 = physical pin 26; the button goes to GND = physical pin 25
SENSORS = ("front", "left", "right")


@dataclass
class Config:
    # ---- arena RULES from the published Arena Specification (not a layout) ----
    arena_mm: float = 3000.0          # §2 outer square (inner faces of the outer walls)
    cell_mm: float = 100.0            # §6.1 grid
    obstacle_len_mm: float = 400.0    # §2 fixed obstacle 400 x 100
    obstacle_thick_mm: float = 100.0
    inner_side_mm: float = 1400.0     # §2 inner square side; centred (fallback only)
    start_spot_cells: int = 3         # §3.1 start spot = 3x3 corner cells
    use_spec_fallback: bool = True    # if a face of the inner square was not measured
    # ---- robot geometry (MEASURE with a ruler; distances from the CENTRE MARK) ----
    wheel_diameter_mm: float = 40.0
    wheel_track_mm: float = 120.0     # wheel-centre to wheel-centre
    track_scale: float = 1.08         # effective/geometric track for pivots (skid); learned on practice laps
    wheel_ratio: float = 1.0          # right/left wheel-size ratio (floor test d, learned on practice laps)
    axle_offset_mm: float = 0.0       # + if the wheel axle is AHEAD of the centre mark
    front_sensor_x_mm: float = 65.0   # centre mark -> front transducer face
    side_sensor_y_mm: float = 65.0    # centre mark -> side transducer face (left & right)
    side_sensor_x_mm: float = 0.0     # side sensors ahead (+) / behind (-) of the centre mark
    robot_half_mm: float = 55.0       # half of the 110 mm body
    temperature_c: float = 22.0       # speed of sound
    # ---- navigation ----
    lane_mm: float = 150.0            # centre-to-wall distance (= start X: 150 mm from both walls)
    cruise_mm_s: float = 130.0        # gentle on purpose: no tyre slip, sonar keeps up (capped at 80 % of top speed)
    approach_min_mm_s: float = 45.0
    approach_gain: float = 0.45       # extra speed per mm of remaining stopping distance (slows from ~230 mm)
    creep_mm_s: float = 42.0
    pivot_rate_min: float = 0.75      # rad/s  (wheel speed stays above min_wheel_mm_s)
    pivot_rate_max: float = 1.50      # slow pivots: the tyres do not skid
    pivot_gain: float = 2.4
    pivot_tol_deg: float = 2.0
    follow_k_e: float = 0.007         # rad per mm of wall-distance error
    follow_phi_max: float = 0.24      # rad (14 deg): beyond ~15 deg an HC-SR04 starts missing the wall
    follow_k_phi: float = 2.3         # 1/s
    omega_max: float = 0.9            # rad/s while driving
    run_limit_s: float = 288.0        # stop and freeze before the 300 s limit
    home_box_mm: float = 320.0
    # ---- control timing ----
    tick_s: float = 0.033             # 30 Hz control loop
    ping_interval_s: float = 0.065    # >= 60 ms between HC-SR04 pings (datasheet): no echoes heard by the next sensor
    # ---- motor / wheel speed control ----
    max_pwm: float = 75.0             # headroom for speed; grip is protected by the acceleration limits
    pwm_frequency_hz: int = 1000
    speed_kp: float = 0.10            # % PWM per mm/s
    speed_ki: float = 0.60            # % PWM per mm
    # ---- minimum-command threshold and smoothing (no tiny, unexecutable commands) ----
    min_wheel_mm_s: float = 38.0      # a moving wheel is never asked for less than this
    min_pwm: float = 0.0              # floor PWM; 0 = derive from calibration (menu 4 b / e)
    pivot_extra_pwm: float = 6.0      # pivots scrub the tyres: extra floor PWM
    kick_pwm: float = 6.0             # extra PWM for 0.08 s when a wheel starts from rest
    accel_mm_s2: float = 400.0        # smooth speed-up (no wheel spin)
    decel_mm_s2: float = 700.0
    ang_accel_rad_s2: float = 6.0
    # ---- minimum distance to obstacles (from the sonar faces, which stick out 10 mm past the body) ----
    min_clearance_mm: float = 75.0    # competition hard floor: never drive closer (nominal 85 = start X)
    side_clearance_mm: float = 60.0   # steer away if a side comes closer than this
    general_clearance_mm: float = 100.0   # menu 2 (rooms): keeps >= 10 cm from everything
    # ---- anti-stall supervisor ----
    idle_limit_s: float = 1.5         # no motor command this long (not finished) -> recovery
    stall_limit_s: float = 1.6        # commanded but wheels not turning this long -> recovery
    # ---- general mapping (menu 2) ----
    general_room_mm: float = 6000.0   # menu 2 map extent = 2x this, start in the middle
    swap_side_sonars: bool = False    # set by calibration if left/right modules are crossed
    # ---- hardware selection ----
    gpio_backend: str = "auto"        # auto | pigpio | rpigpio
    web_dashboard_port: int = 8765

    @property
    def grid_n(self) -> int:
        return int(round(self.arena_mm / self.cell_mm))

    @property
    def track_eff(self) -> float:
        return self.wheel_track_mm * self.track_scale

    @property
    def sound_mm_per_us(self) -> float:
        return (331.3 + 0.606 * self.temperature_c) / 1000.0

    def mount(self, name: str) -> tuple[float, float, float]:
        """(forward, left, angle) of a transducer relative to the centre mark."""
        if name == "front":
            return self.front_sensor_x_mm, 0.0, 0.0
        if name == "left":
            return self.side_sensor_x_mm, self.side_sensor_y_mm, math.pi / 2
        return self.side_sensor_x_mm, -self.side_sensor_y_mm, -math.pi / 2


def load_config(path: Path = CONFIG_PATH) -> Config:
    cfg = Config()
    if path.exists():
        try:
            data = json.loads(path.read_text())
            names = {f.name for f in fields(Config)}
            for key, value in data.items():
                if key in names:
                    setattr(cfg, key, type(getattr(cfg, key))(value))
        except Exception as exc:  # never let a bad config file stop the robot
            print(f"WARNING: {path.name} ignored ({exc})")
    return cfg


def save_config_values(updates: dict, path: Path = CONFIG_PATH) -> None:
    data = {}
    if path.exists():
        try:
            data = json.loads(path.read_text())
        except Exception:
            data = {}
    data.update(updates)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


@dataclass
class MotorCalibration:
    """Encoder / motor mapping.  Reads the file written by the OLD program's
    Mode 3 (mapping_version 3), so an existing calibration keeps working."""
    counts_per_rev: dict
    encoder_forward_sign: dict
    encoder_logical_source: dict
    motor_forward_invert: dict
    speed_curves: dict                # side_direction -> [(speed_mm_s, pwm)] sorted
    measured_curves: bool = False
    floor_pwm: dict = field(default_factory=dict)   # "straight"/"pivot" -> PWM that moves the robot on the floor
    encoder_mode: dict = field(default_factory=dict)  # raw channel -> "auto" | "quad" | "single"
    motor_swap: bool = False                          # True: logical left motor is on TB6612 channel B

    def floor_min(self, side: str, sign: int, pivot: bool, cfg: Config) -> float:
        """Smallest PWM that actually turns this wheel ON THE FLOOR.  Every
        non-zero command is lifted to at least this value (motor dead band)."""
        if cfg.min_pwm > 0:
            base = cfg.min_pwm
        elif "straight" in self.floor_pwm:
            base = float(self.floor_pwm["straight"])
        else:
            # lowest PWM that spun the raised wheel + margin for the robot's weight
            pts = self.speed_curves[f"{side}_{'forward' if sign > 0 else 'reverse'}"]
            base = pts[0][1] + (6.0 if self.measured_curves else 0.0)
        if pivot:
            if "pivot" in self.floor_pwm and cfg.min_pwm <= 0:
                return max(base, float(self.floor_pwm["pivot"]))
            return base + cfg.pivot_extra_pwm
        return base

    @staticmethod
    def default() -> "MotorCalibration":
        nominal = [(35.0, 38.0), (48.0, 42.0), (61.0, 46.0), (74.0, 50.0),
                   (87.0, 54.0), (97.0, 57.0), (105.0, 60.0)]
        return MotorCalibration(
            counts_per_rev={"left": 1260, "right": 1449},
            encoder_forward_sign={"left": 1, "right": 1},
            encoder_logical_source={"left": "left", "right": "right"},
            motor_forward_invert={"left": False, "right": False},
            speed_curves={f"{s}_{d}": list(nominal) for s in ("left", "right")
                          for d in ("forward", "reverse")},
        )

    def mm_per_tick(self, side: str, cfg: Config) -> float:
        return math.pi * cfg.wheel_diameter_mm / float(self.counts_per_rev[side])


def load_calibration(path: Path = CALIBRATION_PATH) -> MotorCalibration:
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found - run calibration first (menu 4 -> a)")
    data = json.loads(path.read_text())
    # A file written for the old encoder pin table: its channel mapping no longer applies.
    # Use the current pin table (left wheel = ENCODER_PINS["left"]); the start check fixes the rest.
    pins_changed = data.get("encoder_gpio") not in (None, {s: list(ENCODER_PINS[s]) for s in ("left", "right")})
    cal = MotorCalibration.default()
    cpr = data["counts_per_rev"]
    cal.counts_per_rev = {s: int(cpr[s]) for s in ("left", "right")}
    if min(cal.counts_per_rev.values()) < 50:
        raise ValueError("counts_per_rev implausibly small - recalibrate")
    signs = data["encoder_forward_sign"]
    cal.encoder_forward_sign = {s: (1 if int(signs[s]) > 0 else -1) for s in ("left", "right")}
    src = data.get("encoder_logical_source", {"left": "left", "right": "right"})
    if pins_changed or not isinstance(src, dict) or set(src.values()) != {"left", "right"}:
        src = {"left": "left", "right": "right"}
    cal.encoder_logical_source = {"left": src["left"], "right": src["right"]}
    inv = data.get("motor_forward_invert", {"left": False, "right": False})
    cal.motor_forward_invert = {s: bool(inv[s]) for s in ("left", "right")}
    curves = data.get("speed_curves", {})
    for key in list(cal.speed_curves):
        pts = curves.get(key)
        if pts and len(pts) >= 2:
            cal.speed_curves[key] = sorted((float(p["speed_mm_s"]), float(p["pwm"])) for p in pts)
    cal.measured_curves = data.get("speed_curve_source") == "measured_raised_wheels"
    em = data.get("encoder_mode") or {}
    cal.encoder_mode = {k: v for k, v in em.items() if k in ("left", "right") and v in ("auto", "quad", "single", "none")}
    cal.motor_swap = bool(data.get("motor_swap", False))
    fp = data.get("floor_pwm") or {}
    cal.floor_pwm = {k: float(v) for k, v in fp.items() if k in ("straight", "pivot") and 5.0 <= float(v) <= 100.0}
    return cal


# =============================================================================
# 2. GEOMETRY
# =============================================================================
# World frame: origin = corner of the start spot (inner faces of the outer
# walls), +x = the direction the robot faces at the start (along the wall on
# its RIGHT), +y = to the robot's left.  Seen from above with +x to the right
# and +y up, the start spot is at the bottom-left of the display.
# Cardinal index k: 0=+x (E), 1=+y (N), 2=-x (W), 3=-y (S).

CARD = (0.0, math.pi / 2, math.pi, -math.pi / 2)
FWD = ((1, 0), (0, 1), (-1, 0), (0, -1))


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def nearest_card(theta: float) -> int:
    return min(range(4), key=lambda k: abs(wrap(theta - CARD[k])))


def along(k: int, x: float, y: float, A: float) -> float:
    """Distance travelled along cardinal k measured from the wall BEHIND."""
    return (x, y, A - x, A - y)[k % 4]


def perp_right(k: int, x: float, y: float, A: float) -> float:
    """Distance from the outer wall on the RIGHT when heading k."""
    return (y, A - x, A - y, x)[k % 4]


def axis_of(k: int) -> int:
    return 0 if k % 2 == 0 else 1   # 0 = x, 1 = y


def sensor_pose(cfg: Config, x: float, y: float, th: float, name: str) -> tuple[float, float, float]:
    fx, fy, a = cfg.mount(name)
    c, s = math.cos(th), math.sin(th)
    return x + fx * c - fy * s, y + fx * s + fy * c, wrap(th + a)


def cell_of(cfg: Config, x: float, y: float) -> Optional[tuple[int, int]]:
    n = cfg.grid_n
    c, r = int(math.floor(x / cfg.cell_mm)), int(math.floor(y / cfg.cell_mm))
    if 0 <= r < n and 0 <= c < n:
        return r, c
    return None


# =============================================================================
# 3. HARDWARE LAYER  (pigpio preferred, RPi.GPIO fallback)
# =============================================================================

class PigpioBackend:
    """pigpio daemon: hardware PWM on BCM12/13, edge callbacks carry the level
    and a microsecond hardware tick, so echo timing is exact and no encoder
    transition is lost even when Python is busy."""
    name = "pigpio"
    async_echo = True
    exact_levels = True

    def __init__(self, cfg: Config):
        import pigpio  # type: ignore
        self.pg = pigpio
        self.pi = pigpio.pi()
        if not self.pi.connected:
            raise RuntimeError("pigpio daemon is not running (sudo systemctl enable --now pigpiod)")
        self.freq = int(cfg.pwm_frequency_hz)
        self._cbs: list = []
        self._hw: set[int] = set()

    def out(self, pin: int, value: int = 0) -> None:
        self.pi.set_mode(pin, self.pg.OUTPUT)
        self.pi.write(pin, 1 if value else 0)

    def inp(self, pin: int, pull: str) -> None:
        self.pi.set_mode(pin, self.pg.INPUT)
        self.pi.set_pull_up_down(pin, {"up": self.pg.PUD_UP, "down": self.pg.PUD_DOWN,
                                       "off": self.pg.PUD_OFF}[pull])

    def write(self, pin: int, value: int) -> None:
        self.pi.write(pin, 1 if value else 0)

    def read(self, pin: int) -> int:
        return int(self.pi.read(pin))

    def pwm_setup(self, pin: int) -> None:
        try:
            self.pi.hardware_PWM(pin, self.freq, 0)
            self._hw.add(pin)
        except Exception:
            self.pi.set_PWM_frequency(pin, self.freq)
            self.pi.set_PWM_range(pin, 1000)
            self.pi.set_PWM_dutycycle(pin, 0)

    def pwm(self, pin: int, duty: float) -> None:
        duty = clamp(duty, 0.0, 100.0)
        if pin in self._hw:
            self.pi.hardware_PWM(pin, self.freq, int(duty * 10000))
        else:
            self.pi.set_PWM_dutycycle(pin, int(duty * 10))

    def on_edge(self, pin: int, func: Callable[[int, int, int], None]) -> None:
        self._cbs.append(self.pi.callback(pin, self.pg.EITHER_EDGE,
                                          lambda g, lvl, tick: func(g, lvl, tick)))

    def glitch_filter(self, pin: int, us: int) -> None:
        try:
            self.pi.set_glitch_filter(pin, us)
        except Exception:
            pass

    def trigger(self, pin: int) -> None:
        self.pi.gpio_trigger(pin, 10, 1)

    def tick_diff(self, a: int, b: int) -> int:
        return self.pg.tickDiff(a, b)

    def measure_echo_us(self, trig: int, echo: int, timeout_s: float) -> Optional[float]:
        raise NotImplementedError

    def close(self) -> None:
        for cb in self._cbs:
            try:
                cb.cancel()
            except Exception:
                pass
        for pin in self._hw:
            try:
                self.pi.hardware_PWM(pin, self.freq, 0)
            except Exception:
                pass
        try:
            self.pi.stop()
        except Exception:
            pass


class RPiGPIOBackend:
    """Fallback.  Echo pulses are timed by busy-waiting (a few mm of jitter);
    encoder edges are decoded with missed-edge recovery."""
    name = "RPi.GPIO"
    async_echo = False
    exact_levels = False

    def __init__(self, cfg: Config):
        import RPi.GPIO as GPIO  # type: ignore
        self.G = GPIO
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        self.freq = int(cfg.pwm_frequency_hz)
        self._pwm: dict[int, Any] = {}
        sys.setswitchinterval(0.0005)   # let edge callbacks run promptly

    def out(self, pin: int, value: int = 0) -> None:
        self.G.setup(pin, self.G.OUT, initial=self.G.HIGH if value else self.G.LOW)

    def inp(self, pin: int, pull: str) -> None:
        self.G.setup(pin, self.G.IN, pull_up_down={"up": self.G.PUD_UP, "down": self.G.PUD_DOWN,
                                                    "off": self.G.PUD_OFF}[pull])

    def write(self, pin: int, value: int) -> None:
        self.G.output(pin, self.G.HIGH if value else self.G.LOW)

    def read(self, pin: int) -> int:
        return int(self.G.input(pin))

    def pwm_setup(self, pin: int) -> None:
        self.G.setup(pin, self.G.OUT, initial=self.G.LOW)   # RPi.GPIO.PWM needs an output channel
        p = self.G.PWM(pin, self.freq)
        p.start(0)
        self._pwm[pin] = p

    def pwm(self, pin: int, duty: float) -> None:
        self._pwm[pin].ChangeDutyCycle(clamp(duty, 0.0, 100.0))

    def on_edge(self, pin: int, func: Callable[[int, int, int], None]) -> None:
        G = self.G
        self.G.add_event_detect(pin, G.BOTH,
                                callback=lambda ch: func(ch, int(G.input(ch)),
                                                         int(time.perf_counter() * 1e6) & 0xFFFFFFFF))

    def glitch_filter(self, pin: int, us: int) -> None:
        pass

    def trigger(self, pin: int) -> None:
        raise NotImplementedError

    def tick_diff(self, a: int, b: int) -> int:
        return (b - a) & 0xFFFFFFFF

    def measure_echo_us(self, trig: int, echo: int, timeout_s: float) -> Optional[float]:
        G, pc = self.G, time.perf_counter
        if G.input(echo):
            return None                      # previous echo still in progress
        G.output(trig, G.HIGH)
        t = pc()
        while pc() - t < 12e-6:
            pass
        G.output(trig, G.LOW)
        t0 = pc()
        while not G.input(echo):
            if pc() - t0 > 0.004:
                return None
        start = pc()
        while G.input(echo):
            if pc() - start > timeout_s:
                return None
        return (pc() - start) * 1e6

    def close(self) -> None:
        for p in self._pwm.values():
            try:
                p.stop()
            except Exception:
                pass
        try:
            self.G.cleanup()
        except Exception:
            pass


def make_backend(cfg: Config, preference: str = "auto"):
    errors = []
    order = {"auto": ("pigpio", "rpigpio"), "pigpio": ("pigpio",), "rpigpio": ("rpigpio",)}[preference]
    for name in order:
        try:
            return PigpioBackend(cfg) if name == "pigpio" else RPiGPIOBackend(cfg)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    raise RuntimeError("No GPIO backend available: " + " | ".join(errors))


QUAD = {(0, 1): 1, (1, 3): 1, (3, 2): 1, (2, 0): 1,
        (1, 0): -1, (3, 1): -1, (2, 3): -1, (0, 2): -1}


class QuadDecoder:
    """x4 quadrature decoder.  A skipped state (one missed edge) is counted as
    two steps in the last known direction instead of being thrown away."""

    def __init__(self, backend, pins: tuple[int, int]):
        self.b = backend
        self.pa, self.pb = pins
        self.lock = threading.Lock()
        self.count = 0
        self.errors = 0
        self.last_dir = 0
        self.ea = 0            # raw edges seen on phase A / phase B (works even if one phase is dead)
        self.eb = 0
        backend.inp(self.pa, "off")
        backend.inp(self.pb, "off")
        self.la = backend.read(self.pa)
        self.lb = backend.read(self.pb)
        self.state = (self.la << 1) | self.lb
        backend.glitch_filter(self.pa, 8)
        backend.glitch_filter(self.pb, 8)
        backend.on_edge(self.pa, self._edge)
        backend.on_edge(self.pb, self._edge)

    def _edge(self, pin: int, level: int, _tick: int) -> None:
        if level not in (0, 1):
            return
        with self.lock:
            if pin == self.pa:
                self.ea += 1
            else:
                self.eb += 1
            if self.b.exact_levels:
                if pin == self.pa:
                    self.la = level
                else:
                    self.lb = level
            else:
                self.la = self.b.read(self.pa)
                self.lb = self.b.read(self.pb)
            new = (self.la << 1) | self.lb
            if new == self.state:
                return
            step = QUAD.get((self.state, new))
            if step is None:
                self.errors += 1
                step = 2 * self.last_dir
            else:
                self.last_dir = step
            self.count += step
            self.state = new

    def read(self) -> int:
        with self.lock:
            return self.count

    def snapshot(self) -> tuple[int, int, int, int]:
        with self.lock:
            return self.count, self.ea, self.eb, self.errors

    def edges_equiv(self) -> int:
        """Movement in quadrature-step units from edge counts alone (no direction):
        2 x edges of the busier phase.  Correct with both phases or with one dead."""
        with self.lock:
            return 2 * max(self.ea, self.eb)

    def quad_ok(self) -> bool:
        """True when both phases switch and the x4 decode agrees with the edge count."""
        with self.lock:
            hi, lo = max(self.ea, self.eb), min(self.ea, self.eb)
            if hi < 20:
                return True
            return lo >= 0.3 * hi and abs(self.count) >= 0.5 * (self.ea + self.eb)

    def reset(self) -> None:
        with self.lock:
            self.count = 0
            self.ea = 0
            self.eb = 0
            self.errors = 0
            self.last_dir = 0


class MotorDriver:
    """TB6612FNG.  duty > 0 = logical forward, < 0 reverse, 0 = SHORT BRAKE."""

    def __init__(self, backend, cfg: Config, cal: MotorCalibration):
        self.b, self.cfg, self.cal = backend, cfg, cal
        self.dir = {"left": 1, "right": 1}     # last commanded direction per logical wheel
        backend.out(STBY_PIN, 0)
        for pins in MOTOR_PINS.values():
            backend.out(pins["in1"], 0)
            backend.out(pins["in2"], 0)
            backend.pwm_setup(pins["pwm"])

    def enable(self, on: bool) -> None:
        self.b.write(STBY_PIN, 1 if on else 0)

    def set(self, side: str, duty: float) -> None:
        ch = side
        if getattr(self.cal, "motor_swap", False):
            ch = "right" if side == "left" else "left"
        pins = MOTOR_PINS[ch]
        if abs(duty) >= 0.5:
            self.dir[side] = 1 if duty > 0 else -1
        if abs(duty) < 0.5:
            self.b.pwm(pins["pwm"], 0)
            self.b.write(pins["in1"], 1)
            self.b.write(pins["in2"], 1)       # short brake
            return
        forward = duty > 0
        if self.cal.motor_forward_invert[side]:
            forward = not forward
        self.b.write(pins["in1"], 1 if forward else 0)
        self.b.write(pins["in2"], 0 if forward else 1)
        self.b.pwm(pins["pwm"], min(self.cfg.max_pwm, abs(duty)))

    def coast_all(self) -> None:
        for pins in MOTOR_PINS.values():
            self.b.pwm(pins["pwm"], 0)
            self.b.write(pins["in1"], 0)
            self.b.write(pins["in2"], 0)

    def brake_all(self) -> None:
        for side in MOTOR_PINS:
            self.set(side, 0.0)


@dataclass
class Reading:
    name: str
    d: Optional[float]      # mm from the transducer face, None = no usable echo
    t: float                # time the ping was fired


class SonarArray:
    MAX_MM = 2500.0
    MIN_MM = 20.0

    def __init__(self, backend, cfg: Config):
        self.b, self.cfg = backend, cfg
        self.lock = threading.Lock()
        self.pending: Optional[dict] = None
        self.done: list[Reading] = []
        self.pins = {n: dict(p) for n, p in SONAR_PINS.items()}
        for p in self.pins.values():
            backend.out(p["trig"], 0)
            backend.inp(p["echo"], "down")
        self.echo_to_name = {p["echo"]: n for n, p in self.pins.items()}
        if backend.async_echo:
            for p in self.pins.values():
                backend.on_edge(p["echo"], self._edge)
        if cfg.swap_side_sonars:
            self.swap_sides()

    def swap_sides(self) -> None:
        """Exchange which physical module is called 'left' and 'right'."""
        with self.lock:
            self.pins["left"], self.pins["right"] = self.pins["right"], self.pins["left"]
            self.echo_to_name = {p["echo"]: n for n, p in self.pins.items()}
            self.pending = None

    def _to_mm(self, us: float) -> Optional[float]:
        d = us * self.cfg.sound_mm_per_us / 2.0
        return d if self.MIN_MM <= d <= self.MAX_MM else None

    def _edge(self, pin: int, level: int, tick: int) -> None:
        with self.lock:
            p = self.pending
            if p is None or self.echo_to_name.get(pin) != p["name"]:
                return
            if level == 1:
                p["rise"] = tick
            elif level == 0 and p.get("rise") is not None:
                us = self.b.tick_diff(p["rise"], tick)
                self.done.append(Reading(p["name"], self._to_mm(us), p["t"]))
                self.pending = None

    def cycle(self, fire: Optional[str], now: float) -> list[Reading]:
        """Collect finished readings, then fire the requested sensor."""
        with self.lock:
            if self.pending is not None:     # no falling edge in time -> no echo
                self.done.append(Reading(self.pending["name"], None, self.pending["t"]))
                self.pending = None
            out, self.done = self.done, []
        if fire is None:
            return out
        p = self.pins[fire]
        if self.b.async_echo:
            if self.b.read(p["echo"]):
                out.append(Reading(fire, None, now))
                return out
            with self.lock:
                self.pending = {"name": fire, "t": now, "rise": None}
            self.b.trigger(p["trig"])
        else:
            us = self.b.measure_echo_us(p["trig"], p["echo"], 0.0155)
            out.append(Reading(fire, None if us is None else self._to_mm(us), now))
        return out


class WheelController:
    """Per-wheel speed loop that never sends a command the motor cannot execute.

      * feed-forward from the PWM->speed curve + PI trim on encoder speed
      * FLOOR: any non-zero command is at least the dead-band PWM measured on
        the floor (menu 4 e) - more for pivots, where the tyres scrub
      * KICK: +kick_pwm for 0.12 s whenever a wheel starts from rest / reverses
      * STALL BOOST: commanded but not turning -> PWM ramps up automatically
        (and the floor learned for the rest of the run), so the robot can
        never sit there humming with a too-small duty cycle."""

    def __init__(self, cfg: Config, cal: MotorCalibration, side: str):
        self.cfg, self.cal, self.side = cfg, cal, side
        self.curves = {1: sorted(cal.speed_curves[f"{side}_forward"]),
                       -1: sorted(cal.speed_curves[f"{side}_reverse"])}
        self.learned = {1: 0.0, -1: 0.0}
        self.was_moving = False
        self.bumped = False
        self.roll_age = 9.9
        self.hit_hold = 0.0
        self.i = 0.0
        self.sign = 0
        self.kick_t = 0.0
        self.stall_t = 0.0
        self.boost = 0.0
        self.duty = 0.0

    def ff(self, sign: int, v: float) -> float:
        pts = self.curves[sign]
        if v <= pts[0][0]:
            (s0, p0), (s1, p1) = pts[0], pts[1]
        elif v >= pts[-1][0]:
            (s0, p0), (s1, p1) = pts[-2], pts[-1]
        else:
            for (s0, p0), (s1, p1) in zip(pts, pts[1:]):
                if s0 <= v <= s1:
                    break
        if s1 - s0 < 1e-6:
            return p1
        return p0 + (v - s0) * (p1 - p0) / (s1 - s0)

    def top_speed(self, sign: int = 1) -> float:
        """Speed reached at max_pwm (curve extrapolated if it stops short)."""
        pts = self.curves[sign]
        (s0, p0), (s1, p1) = pts[-2], pts[-1]
        if p1 - p0 < 1e-6:
            return s1
        return max(s1 if self.cfg.max_pwm >= p1 else 0.0,
                   s0 + (self.cfg.max_pwm - p0) * (s1 - s0) / (p1 - p0))

    def floor(self, sign: int, pivot: bool) -> float:
        return min(self.cfg.max_pwm, self.cal.floor_min(self.side, sign, pivot, self.cfg) + self.learned[sign])

    def reset(self) -> None:
        self.i = self.boost = self.stall_t = self.kick_t = 0.0
        self.sign = 0
        self.duty = 0.0
        self.was_moving = False
        self.roll_age = 9.9

    def update(self, target: float, measured: float, dt: float, pivot: bool = False) -> float:
        cfg = self.cfg
        if abs(target) < 0.5:
            self.reset()
            return 0.0
        sign = 1 if target > 0 else -1
        if sign != self.sign:
            self.i, self.boost, self.stall_t = 0.0, 0.0, 0.0
            self.kick_t = 0.08
            self.sign = sign
            self.was_moving = False
        mag, meas = abs(target), measured * sign
        err = mag - meas
        self.hit_hold = max(0.0, self.hit_hold - dt)
        floor = self.floor(sign, pivot)
        if meas >= 0.6 * mag:
            self.was_moving = True
            self.roll_age = 0.0
        else:
            self.roll_age += dt
        if meas < 0.25 * mag:                       # commanded but (almost) not turning
            self.stall_t += dt
            sudden = (not pivot) and mag >= 55.0 and self.was_moving and self.roll_age < 0.30
            if sudden or self.hit_hold > 0.0:
                # driving straight at speed and it stopped DEAD within a few ticks: that is a
                # collision, not the dead band.  Never push harder into it (that only spins
                # the tyres and twists the robot) - report it so the robot backs off.
                if self.stall_t > 0.10 and not self.bumped:
                    self.bumped = True
                    self.hit_hold = 0.6
                self.boost = 0.0
                self.i = min(self.i, 0.0)
            elif self.stall_t > 0.15:              # dead band (slow command / start): push through it
                self.boost = min(20.0, self.boost + 30.0 * dt)
        else:
            if self.stall_t > 0.35 and self.boost > 3.0:
                self.learned[sign] = min(8.0, max(self.learned[sign], 0.5 * self.boost))
            self.stall_t = 0.0
            self.boost = max(0.0, self.boost - 30.0 * dt)
        kick = cfg.kick_pwm if self.kick_t > 0.0 else 0.0
        self.kick_t -= dt
        raw = max(floor, self.ff(sign, mag)) + cfg.speed_kp * err + self.i + self.boost + kick
        duty = clamp(raw, floor, cfg.max_pwm)
        if not ((duty >= cfg.max_pwm and err > 0) or (duty <= floor and err < 0)):
            self.i = clamp(self.i + cfg.speed_ki * err * dt, -20.0, 25.0)
        self.duty = duty
        return sign * duty


class DriveMixin:
    """Wheel-speed commands -> PWM, shared by the real robot and the simulator
    (the simulator therefore tests exactly this code)."""

    def _init_drive(self, cfg: Config, cal: MotorCalibration) -> None:
        self.wheel = {s: WheelController(cfg, cal, s) for s in ("left", "right")}
        self.speed = {"left": 0.0, "right": 0.0}
        self.vcmd = {"left": 0.0, "right": 0.0}
        self.slave: Optional[str] = None     # wheel with NO encoder signal: derived from the other wheel
        self.enc_gain = {"left": 1.0, "right": 1.0}   # 1.0 on the robot (simulator fault tests only)

    def _fill_slave(self, d: dict, dt: float) -> dict:
        """One encoder is dead or unreliable: its wheel's travel is taken from the
        commanded speed ratio times how well the HEALTHY wheel followed its command
        (so a blocked robot still reads as blocked, a pivot as a pivot)."""
        for side in ("left", "right"):
            d[side] *= self.enc_gain[side]
        sl = self.slave
        if sl is None:
            return d
        g = "right" if sl == "left" else "left"
        vg, vs = self.vcmd[g], self.vcmd[sl]
        if abs(vs) < 1.0:
            d[sl] = 0.0
        elif abs(vg) > 8.0:
            eff = max(0.0, min(1.2, (d[g] / dt) / vg))
            d[sl] = vs * dt * eff
        else:
            d[sl] = vs * dt * 0.9
        return d

    def _apply_duty(self, side: str, duty: float) -> None:
        raise NotImplementedError

    def command(self, vl: float, vr: float) -> None:
        self.vcmd = {"left": vl, "right": vr}
        pivot = vl * vr < 0.0
        for side, v in (("left", vl), ("right", vr)):
            self._apply_duty(side, self.wheel[side].update(v, self.speed[side], self.dt, pivot))

    def brake(self) -> None:
        for side in ("left", "right"):
            self.wheel[side].reset()
            self._apply_duty(side, 0.0)

    def top_speed(self) -> float:
        return min(self.wheel[s].top_speed(1) for s in ("left", "right"))

    def wheel_speed(self) -> float:
        return max(abs(self.speed["left"]), abs(self.speed["right"]))

    def take_bump(self) -> bool:
        """True once after a wheel that was rolling stopped dead (a collision)."""
        hit = any(w.bumped for w in self.wheel.values())
        for w in self.wheel.values():
            w.bumped = False
            if hit:
                w.was_moving = False
        return hit


class HardwareRobot(DriveMixin):
    """Robot I/O used by every mode.  The simulator implements the same API."""
    is_sim = False

    def __init__(self, cfg: Config, cal: MotorCalibration, backend: str = "auto"):
        self.cfg, self.cal = cfg, cal
        self.backend = make_backend(cfg, backend)
        self.motors = MotorDriver(self.backend, cfg, cal)
        self.dec = {raw: QuadDecoder(self.backend, ENCODER_PINS[raw]) for raw in ("left", "right")}
        self.sonar = SonarArray(self.backend, cfg)
        self.backend.inp(START_BUTTON_PIN, "up")
        self.mmpt = {s: cal.mm_per_tick(s, cfg) for s in ("left", "right")}
        self._init_drive(cfg, cal)
        self._acc = {"left": 0.0, "right": 0.0}
        self._last = {}
        self._single = set()
        self.notes = []
        self.prev = self._counts()
        self.t_prev = time.monotonic()
        self.dt = cfg.tick_s
        self.motors.brake_all()
        self.motors.enable(True)

    def _mode(self, ch: str, ea: int, eb: int, err: int) -> str:
        forced = getattr(self.cal, "encoder_mode", {}).get(ch, "auto")
        if forced in ("quad", "single"):
            return forced
        if ch in self._single:
            return "single"
        hi, lo = max(ea, eb), min(ea, eb)
        if hi >= 40 and (lo < 0.15 * hi or err > 0.25 * (ea + eb)):
            self._single.add(ch)
            self.notes.append(f"encoder {ch} (BCM{ENCODER_PINS[ch][0]}/{ENCODER_PINS[ch][1]}): "
                              f"phase edges A={ea} B={eb}, errors={err} -> counting single-channel edges")
            return "single"
        return "quad"

    def _counts(self) -> dict:
        """Logical wheel counts (quadrature steps, + = forward).  A wheel whose encoder
        has only one working phase (or crossed phases) is counted from its edges, with the
        direction taken from the motor command."""
        out = {}
        for s in ("left", "right"):
            ch = self.cal.encoder_logical_source[s]
            q, ea, eb, err = self.dec[ch].snapshot()
            lq, lea, leb = self._last.get(ch, (q, ea, eb))
            self._last[ch] = (q, ea, eb)
            if self._mode(ch, ea, eb, err) == "single":
                inc = 2 * max(ea - lea, eb - leb) * self.motors.dir[s]
            else:
                inc = (q - lq) * self.cal.encoder_forward_sign[s]
            self._acc[s] += inc
            out[s] = self._acc[s]
        return out

    def now(self) -> float:
        return time.monotonic()

    # ------------------------------------------------------------------
    def _edges(self) -> dict:
        return {ch: self.dec[ch].snapshot() for ch in ("left", "right")}

    def _spin(self, side: str, duty: float, secs: float) -> dict:
        """Run ONE motor for secs, brake, return per raw channel (quad delta, edge-equivalent)."""
        a = self._edges()
        t_end = time.monotonic() + secs
        while time.monotonic() < t_end:
            self.motors.set(side, duty)
            time.sleep(0.01)
        self.motors.brake_all()
        time.sleep(0.15)
        b = self._edges()
        return {ch: (b[ch][0] - a[ch][0], 2 * max(b[ch][1] - a[ch][1], b[ch][2] - a[ch][2]),
                     b[ch][1] - a[ch][1], b[ch][2] - a[ch][2]) for ch in a}

    def verify_encoders(self, duty: float = 40.0) -> str:
        """Start-of-run check (about 1.5 s, ends where it began).  Each motor alone is
        turned a little forward and back.  The encoder channel that moves is that
        wheel's; its counting direction and whether both phases work are measured.
        A stale calibration is corrected in memory and in motor_calibration.json.
        An encoder that gives NO signal at all (while the other wheel's is clear) is
        not trusted: that wheel is then followed from the healthy encoder (self.slave).
        If anything else is unclear, nothing is changed."""
        try:
            duty = max(duty, float(self.cal.floor_pwm.get("pivot", 0)) + 6.0)
        except Exception:
            pass
        duty = min(duty, 60.0)
        self.slave = None
        try:
            res, info = {}, []
            for side in ("left", "right"):
                r = self._spin(side, duty, 0.2)
                self._spin(side, -duty, 0.2)                   # undo
                res[side] = r
            best = {}
            for side, r in res.items():
                ch = max(r, key=lambda c: r[c][1])
                best[side] = (ch, r[ch])
                info.append(f"{side} motor -> encoder {ch} (A={r[ch][2]} B={r[ch][3]} edges, quad {r[ch][0]:+d})")
            eq = {side: best[side][1][1] for side in best}
            forced = {s: self.cal.encoder_mode.get(self.cal.encoder_logical_source[s]) == "none"
                      for s in ("left", "right")}
            found, sign, single = {}, {}, {}
            if min(eq.values()) >= 12 and best["left"][0] != best["right"][0] and not any(forced.values()):
                for side in ("left", "right"):
                    ch, (q, e2, ea, eb) = best[side]
                    other = res[side]["right" if ch == "left" else "left"]
                    if other[1] > 0.35 * e2:
                        return "encoder check unclear (" + "; ".join(info) + ") - calibration kept"
                    found[side] = ch
                    good = min(ea, eb) >= 0.3 * max(ea, eb) and abs(q) >= 0.3 * e2
                    single[ch] = not good
                    sign[side] = (1 if q > 0 else -1) if good else self.cal.encoder_forward_sign[side]
                weak = min(eq, key=lambda s: eq[s])
                strong = "right" if weak == "left" else "left"
                ratio = eq[strong] / max(1.0, eq[weak])
                if ratio >= 1.6:
                    # logged only: from a 0.2 s pulse at standstill the motors' break-away
                    # dominates, so this ratio is NOT a reliable encoder fault and is not applied
                    info.append(f"note: {weak} wheel gave 1/{ratio:.1f} of the {strong} wheel's counts "
                                f"in the start pulse (check the {weak} encoder plug/supply if runs drift)")
            else:
                # one wheel gives (almost) no encoder signal: find the healthy one
                okside = [s for s in ("left", "right") if eq[s] >= 40 and not forced[s]]
                if len(okside) != 1:
                    return "encoder check unclear (" + "; ".join(info) + ") - calibration kept"
                g = okside[0]
                b = "right" if g == "left" else "left"
                if eq[b] > 4 and not forced[b]:
                    # the weak wheel did turn its encoder a little: not dead, just unclear
                    return "encoder check unclear (" + "; ".join(info) + ") - calibration kept"
                gch = best[g][0]
                found = {g: gch, b: ("right" if gch == "left" else "left")}
                q, e2, ea, eb = best[g][1]
                good = min(ea, eb) >= 0.3 * max(ea, eb) and abs(q) >= 0.3 * e2
                single = {gch: not good, found[b]: True}
                sign = {g: (1 if q > 0 else -1) if good else self.cal.encoder_forward_sign[g],
                        b: self.cal.encoder_forward_sign[b]}
                self.slave = b
            for ch, sg in single.items():
                if sg:
                    self._single.add(ch)
            changed = (found != self.cal.encoder_logical_source or sign != self.cal.encoder_forward_sign)
            self.cal.encoder_logical_source = dict(found)
            self.cal.encoder_forward_sign = dict(sign)
            mode = getattr(self.cal, "encoder_mode", {})
            msg = "encoder check: " + ("FIXED mapping" if changed else "OK") + " | " + "; ".join(info)
            if any(single.values()):
                msg += " | single-phase counting on " + ",".join(c for c, v in single.items() if v)
            if self.slave:
                msg += (f" | WARNING {self.slave.upper()} ENCODER UNRELIABLE - the {self.slave} wheel is "
                        f"followed from the {'right' if self.slave == 'left' else 'left'} encoder")
            if changed:
                try:
                    data = json.loads(CALIBRATION_PATH.read_text()) if CALIBRATION_PATH.exists() else {}
                    data["encoder_logical_source"] = dict(found)
                    data["encoder_forward_sign"] = dict(sign)
                    data["encoder_gpio"] = {s: list(ENCODER_PINS[s]) for s in ("left", "right")}
                    data["encoder_mode"] = dict(mode)
                    if "counts_per_rev" in data:
                        CALIBRATION_PATH.write_text(json.dumps(data, indent=2))
                        msg += " (saved)"
                except Exception as exc:
                    msg += f" (not saved: {exc})"
            for s in ("left", "right"):
                if forced[s] and self.slave is None:
                    self.slave = s
                    msg += f" | {s} encoder forced OFF in the calibration file"
            return msg
        except Exception as exc:
            return f"encoder check skipped: {exc}"
        finally:
            self.motors.brake_all()
            for s in ("left", "right"):
                self.wheel[s].reset()
                self.speed[s] = 0.0
            self._last = {}
            self.prev = self._counts()
            self.t_prev = time.monotonic()

    def read_wheels(self) -> tuple[float, float]:
        c, t = self._counts(), time.monotonic()
        dt = max(1e-3, t - self.t_prev)
        d = {s: (c[s] - self.prev[s]) * self.mmpt[s] for s in ("left", "right")}
        d = self._fill_slave(d, dt)
        for s in d:
            self.speed[s] = 0.5 * self.speed[s] + 0.5 * d[s] / dt
        self.prev, self.t_prev, self.dt = c, t, dt
        return d["left"], d["right"]

    def _apply_duty(self, side: str, duty: float) -> None:
        self.motors.set(side, duty)

    def sonar_cycle(self, fire: Optional[str], now: Optional[float] = None) -> list[Reading]:
        return self.sonar.cycle(fire, time.monotonic() if now is None else now)

    def button_pressed(self) -> bool:
        return self.backend.read(START_BUTTON_PIN) == 0

    def swap_side_sonars(self) -> None:
        self.sonar.swap_sides()

    def sleep_until(self, t: float) -> None:
        d = t - time.monotonic()
        if d > 0:
            time.sleep(d)

    def encoder_errors(self) -> int:
        return sum(d.errors for d in self.dec.values())

    def close(self) -> None:
        try:
            self.motors.brake_all()
            time.sleep(0.05)
            self.motors.coast_all()
            self.motors.enable(False)
        except Exception:
            pass
        self.backend.close()


# =============================================================================
# 4. SENSOR HISTORY, PING SCHEDULER, POSE ESTIMATOR (LOCALISATION)
# =============================================================================

@dataclass
class Sample:
    t: float
    d: Optional[float]
    x: float           # robot pose (centre mark) when the ping was fired
    y: float
    th: float
    path: float        # odometric path length when the ping was fired
    seq: int


class FrontTracker:
    """What is really ahead, with MEMORY.  An obstacle cannot vanish:
      * no echo -> it is where it was, minus the distance driven since
      * a closer echo is believed at once
      * a sudden much FARTHER echo (the HC-SR04 near field returns nothing or
        a nonsense long range) is only believed when two in a row agree
      * after a turn (> 14 deg) the old value is dropped - it was another wall."""

    def __init__(self) -> None:
        self.d: Optional[float] = None
        self.path = 0.0
        self.th = 0.0
        self.t = -1e9
        self.far: list[float] = []

    def predict(self, path: float, th: float) -> Optional[float]:
        if self.d is None or abs(wrap(th - self.th)) > 0.25:
            return None
        return self.d - max(0.0, path - self.path)

    def update(self, s: Sample) -> None:
        if s.d is None:
            return
        pred = self.predict(s.path, s.th)
        if pred is None or s.d <= pred + 120.0:
            self.d, self.path, self.th, self.t = s.d, s.path, s.th, s.t
            self.far.clear()
            return
        self.far.append(s.d)
        if len(self.far) >= 2 and abs(self.far[-1] - self.far[-2]) < 40.0:
            self.d, self.path, self.th, self.t = s.d, s.path, s.th, s.t
            self.far.clear()

    def value(self, now: float, path: float, th: float, max_age: float = 2.0) -> Optional[float]:
        if now - self.t > max_age:
            return None
        return self.predict(path, th)


class SensorBank:
    def __init__(self) -> None:
        self.hist: dict[str, deque] = {n: deque(maxlen=60) for n in SENSORS}
        self.seq = 0
        self.front = FrontTracker()

    def add(self, name: str, d: Optional[float], t: float, pose: tuple) -> Sample:
        self.seq += 1
        s = Sample(t, d, pose[0], pose[1], pose[2], pose[3], self.seq)
        self.hist[name].append(s)
        if name == "front":
            self.front.update(s)
        return s

    def swap_sides(self) -> None:
        self.hist["left"], self.hist["right"] = self.hist["right"], self.hist["left"]

    def last(self, name: str) -> Optional[Sample]:
        h = self.hist[name]
        return h[-1] if h else None

    def fresh(self, name: str, now: float, max_age: float) -> Optional[float]:
        s = self.last(name)
        if s is None or s.d is None or now - s.t > max_age:
            return None
        return s.d

    def robust(self, name: str, now: float, max_age: float = 0.45) -> Optional[float]:
        """Median of the last 3 echoes (<= max_age old): one phantom echo
        cannot jerk the steering."""
        vals = [s.d for s in list(self.hist[name])[-3:] if s.d is not None and now - s.t <= max_age]
        if not vals:
            return None
        last = self.hist[name][-1]
        if last.d is None or now - last.t > max_age:
            return None
        return float(np.median(vals))

    def since(self, name: str, seq: int) -> list[Sample]:
        return [s for s in self.hist[name] if s.seq > seq]

    def median_after(self, name: str, t0: float, k: int = 3) -> Optional[float]:
        vals = [s.d for s in self.hist[name] if s.t >= t0 and s.d is not None][-k:]
        return float(np.median(vals)) if len(vals) >= min(k, 2) else None


class PingScheduler:
    """Weighted round robin: exactly one HC-SR04 fires per control tick, so
    sensors never hear each other's pings."""

    def __init__(self) -> None:
        self.credit = {n: 0.0 for n in SENSORS}

    def next(self, weights: dict) -> Optional[str]:
        total = sum(max(0.0, w) for w in weights.values())
        if total <= 0:
            return None
        for n in SENSORS:
            self.credit[n] += max(0.0, weights.get(n, 0.0))
        pick = max(SENSORS, key=lambda n: self.credit[n])
        self.credit[pick] -= total
        return pick


class PoseEstimator:
    """Differential-drive odometry of the CENTRE MARK (the axle may be offset)
    plus absolute corrections from wall observations."""

    def __init__(self, cfg: Config, x: float, y: float, th: float):
        self.cfg = cfg
        self.x, self.y, self.th = x, y, th
        self.path = 0.0
        self.scale = 1.0          # learned odometry scale (true / encoder distance)
        self.track_mult = 1.0     # learned pivot skid factor (true / configured track)
        self.ratio = cfg.wheel_ratio   # right/left wheel-size ratio (stops straight legs curving), learned

    @property
    def track(self) -> float:
        return self.cfg.track_eff * self.track_mult

    def predict(self, dl: float, dr: float) -> None:
        dl *= self.scale / self.ratio
        dr *= self.scale * self.ratio
        ds = 0.5 * (dl + dr)
        dth = (dr - dl) / self.track
        a = self.cfg.axle_offset_mm
        ax = self.x + a * math.cos(self.th)
        ay = self.y + a * math.sin(self.th)
        mid = self.th + 0.5 * dth
        ax += ds * math.cos(mid)
        ay += ds * math.sin(mid)
        self.th = wrap(self.th + dth)
        self.x = ax - a * math.cos(self.th)
        self.y = ay - a * math.sin(self.th)
        self.path += abs(ds)

    def set_axis(self, axis: int, value: float, gain: float = 1.0) -> float:
        cur = self.x if axis == 0 else self.y
        delta = gain * (value - cur)
        if axis == 0:
            self.x += delta
        else:
            self.y += delta
        return delta

    def learn_ratio(self, drift: float, path: float, gain: float = 0.25) -> None:
        """drift = heading error (est - true, rad) that built up over `path` mm
        of straight driving: a wheel-size mismatch.  Adjust the ratio."""
        if 150.0 <= path <= 4000.0 and abs(drift) < 0.3:
            self.ratio = clamp(self.ratio - gain * (drift / path) * 0.5 * self.track, 0.95, 1.05)

    def nudge_heading(self, delta: float) -> None:
        self.th = wrap(self.th + delta)

    def snapshot(self) -> tuple:
        return (self.x, self.y, self.th, self.path)


class RatioLearner:
    """Collects the heading drift measured between wall-trend fixes while the
    robot drives straight, and turns it into the wheel-size ratio.  Any pivot
    (whose skid error is a different thing) restarts the collection."""

    def __init__(self, est: "PoseEstimator"):
        self.est = est
        self.reset()

    def reset(self) -> None:
        self.last_path: Optional[float] = None
        self.resid = 0.0
        self.drift = 0.0
        self.path = 0.0

    def fix(self, bias: float, applied: float, path_now: float) -> None:
        """A heading fix measured `bias` (est - true) and corrected `applied`."""
        if self.last_path is not None:
            self.drift += bias - self.resid
            self.path += path_now - self.last_path
            if self.path >= 300.0:
                self.est.learn_ratio(self.drift, self.path)
                self.drift = self.path = 0.0
        self.resid = bias - applied
        self.last_path = path_now


# =============================================================================
# 5. MAPPING
# =============================================================================

class ArenaMapper:
    """Competition grid map built ONLY from this run's sonar observations.

    Evidence layers (30 x 30):
      F  free-space evidence (narrow cone ray tracing of every echo)
      H  wall-face evidence  (echo runs with the HC-SR04 beam spread removed)
      S  cells the robot's centre actually passed through (certainly free)
    Interpretation (re-done during the run and frozen at its end):
      inner square = rectangle whose faces are measured as sonar faces in the
                     central band (corridor width), snapped to the cell grid;
      obstacles    = 4x1 segments at LEGAL attachment positions (Arena Spec
                     §3.2) accepted only with enough face evidence, little
                     free-space contradiction and no swept cell inside.
    """
    HIT_RANGE = {"front": 520.0, "left": 950.0, "right": 950.0}
    FREE_RANGE = 1800.0
    H_MIN = 2.0
    SCORE_MIN = 2.0
    FREE_PENALTY = 0.35

    def __init__(self, cfg: Config):
        self.cfg = cfg
        n = cfg.grid_n
        self.N = n
        self.F = np.zeros((n, n), dtype=np.float32)
        self.H = np.zeros((n, n), dtype=np.float32)
        self.S = np.zeros((n, n), dtype=np.int32)
        self.obs: list[list] = []        # [name, x, y, th, d, seg, path]
        self.traj: list[list] = []       # [x, y, path]
        self.anchor = {0: (0, 0, 0.0), 1: (0, 0, 0.0)}
        self.binary = np.zeros((n, n), dtype=np.uint8)
        self.frozen: Optional[np.ndarray] = None
        self.inner: Optional[tuple[int, int, int, int]] = None
        self.inner_source = "none"
        self.obstacles: list[tuple] = []
        self.faces: dict = {}
        self.rebuilds = 0
        self.lock = threading.Lock()

    # ---------------------------------------------------------------- input
    def add_reading(self, name: str, s: Sample, seg: int, straight: bool) -> None:
        if self.frozen is not None or not straight:
            return
        self.obs.append([name, s.x, s.y, s.th, s.d, seg, s.path])
        if s.d is not None and s.d <= self.FREE_RANGE:
            self._free_rays(name, s.x, s.y, s.th, s.d)

    def add_pose(self, x: float, y: float, path: float) -> None:
        if self.frozen is not None:
            return
        if not self.traj or abs(path - self.traj[-1][2]) >= 15.0:
            self.traj.append([x, y, path])

    def _free_rays(self, name: str, x: float, y: float, th: float, d: float) -> None:
        sx, sy, a = sensor_pose(self.cfg, x, y, th, name)
        stop = d - 55.0
        if stop <= 40.0:
            return
        cs, n = self.cfg.cell_mm, self.N
        seen = set()
        for da in (-0.07, 0.0, 0.07):
            ca, sa = math.cos(a + da), math.sin(a + da)
            r = 30.0
            while r < stop:
                c, rr = int((sx + ca * r) // cs), int((sy + sa * r) // cs)
                if 0 <= rr < n and 0 <= c < n:
                    seen.add((rr, c))
                r += 30.0
        for cell in seen:
            self.F[cell] += 1.0

    def touch_anchor(self, axis: int, path: float) -> None:
        """Axis was just observed absolutely (continuous wall correction)."""
        self.anchor[axis] = (len(self.obs), len(self.traj), path)

    def anchor_axis(self, axis: int, delta: float, path_now: float) -> None:
        """An absolute correction `delta` was applied on `axis` (front range to
        an outer wall).  Spread it linearly over everything recorded since the
        previous absolute fix on that axis - a small loop closure."""
        i0, j0, p0 = self.anchor[axis]
        span = path_now - p0
        if span > 1.0 and abs(delta) > 0.5:
            idx = 1 if axis == 0 else 2
            for o in self.obs[i0:]:
                o[idx] += delta * clamp((o[6] - p0) / span, 0.0, 1.0)
            for p in self.traj[j0:]:
                p[axis] += delta * clamp((p[2] - p0) / span, 0.0, 1.0)
        self.touch_anchor(axis, path_now)

    # ------------------------------------------------------- interpretation
    def _runs(self) -> list[dict]:
        cfg = self.cfg
        open_runs: dict = {}
        runs: list[dict] = []

        def close(key):
            r = open_runs.pop(key, None)
            if r is not None:
                runs.append(r)

        for o in self.obs:
            name, x, y, th, d, seg, path = o
            key = (name, seg)
            if d is None or d > self.HIT_RANGE[name]:
                r = open_runs.get(key)
                if r is not None:
                    r["miss"] += 1
                    if r["miss"] > 2:
                        close(key)
                continue
            sx, sy, a = sensor_pose(cfg, x, y, th, name)
            kb = nearest_card(a)
            if abs(wrap(a - CARD[kb])) > 0.35:
                close(key)
                continue
            hx, hy = sx + d * math.cos(a), sy + d * math.sin(a)
            q, u = (hx, hy) if kb % 2 == 0 else (hy, hx)
            r = open_runs.get(key)
            if r is not None and (r["kb"] != kb or abs(q - float(np.median(r["q"]))) > 45.0):
                close(key)
                r = None
            if r is None:
                r = {"name": name, "kb": kb, "q": [], "u": [], "d": [], "miss": 0}
                open_runs[key] = r
            r["q"].append(q)
            r["u"].append(u)
            r["d"].append(d)
            r["miss"] = 0
        for key in list(open_runs):
            close(key)
        return runs

    def _interpret(self) -> None:
        cfg, n, A, cs = self.cfg, self.N, self.cfg.arena_mm, self.cfg.cell_mm
        H = np.zeros((n, n), dtype=np.float32)
        S = np.zeros((n, n), dtype=np.int32)
        for x, y, _ in self.traj:
            c = cell_of(cfg, x, y)
            if c:
                S[c] += 1
        face_votes = {k: {} for k in ("yb", "yt", "xl", "xr")}
        mid_lo, mid_hi = A / 2 - 600.0, A / 2 + 600.0
        for r in self._runs():
            kb, cnt = r["kb"], len(r["q"])
            q = float(np.median(r["q"]))
            # echoes from the outer walls themselves are not map cells
            if (kb in (0, 1) and q > A - 60.0) or (kb in (2, 3) and q < 60.0):
                continue
            g = round(q / cs) * cs
            if abs(q - g) <= 35.0:
                q = g
            lo, hi = min(r["u"]), max(r["u"])
            dmed = float(np.median(r["d"]))
            w = max(15.0, 0.26 * dmed)          # HC-SR04 beam half-width at that range
            # inner-square face candidates: long runs in the central band
            length = (hi - w) - (lo + w)
            if length >= 250.0 and hi > mid_lo and lo < mid_hi:
                key = {1: "yb", 3: "yt", 0: "xl", 2: "xr"}[kb]
                band_ok = (450.0 <= q <= 1150.0) if kb in (0, 1) else (A - 1150.0 <= q <= A - 450.0)
                if band_ok:
                    face_votes[key][q] = face_votes[key].get(q, 0.0) + length
            weight = 1.0 if cnt >= 2 else 0.4
            qb = q + (50.0 if kb in (0, 1) else -50.0)        # cell behind the face
            if hi - lo - 2 * w < 40.0:
                us = [0.5 * (lo + hi)] * cnt
            else:
                us = [clamp(u, lo + w, hi - w) for u in r["u"]]
            for u in us:
                px, py = (qb, u) if kb % 2 == 0 else (u, qb)
                c = cell_of(cfg, px, py)
                if c:
                    H[c] += weight
        # ----- inner square
        faces = {}
        for key, votes in face_votes.items():
            if votes:
                bins: dict = {}
                for q, wgt in votes.items():
                    b = round(q / cs) * cs
                    bins[b] = bins.get(b, 0.0) + wgt
                best = max(bins, key=bins.get)
                if bins[best] >= 300.0:
                    faces[key] = (best, bins[best])
        self.faces = faces
        inner, source = self._inner_rect(faces)
        self.inner, self.inner_source = inner, source
        binary = np.zeros((n, n), dtype=np.uint8)
        if inner:
            r0, r1, c0, c1 = inner
            binary[r0:r1, c0:c1] = 1
        # ----- obstacles
        Fc = np.minimum(self.F, 6.0)
        Hwork = H.copy()
        cands = []
        for cells in self._candidates(inner):
            idx = tuple(np.array(cells).T)
            if S[idx].sum() > 0 or binary[idx].any():
                continue
            # a segment with two or more cells clearly seen as free is not a wall
            if int(((self.F[idx] >= 4.0) & (H[idx] < 1.0)).sum()) >= 2:
                continue
            h = float(Hwork[idx].sum())
            if h < self.H_MIN:
                continue
            score = h - self.FREE_PENALTY * float(Fc[idx].sum())
            if score >= self.SCORE_MIN:
                cands.append((score, cells))
        cands.sort(key=lambda t: -t[0])
        accepted = []
        taken = np.zeros((n, n), dtype=bool)
        for score, cells in cands:
            idx = tuple(np.array(cells).T)
            if taken[idx].any():
                continue
            # re-score after earlier acceptances consumed shared evidence
            h = float(Hwork[idx].sum())
            if h < self.H_MIN or h - self.FREE_PENALTY * float(Fc[idx].sum()) < self.SCORE_MIN:
                continue
            if self._touches_parallel(cells, accepted):
                continue
            accepted.append(cells)
            taken[idx] = True
            Hwork[idx] = 0.0
            binary[idx] = 1
        s = cfg.start_spot_cells
        binary[:s, :s] = 0
        self.H, self.S, self.obstacles, self.binary = H, S, accepted, binary

    def _inner_rect(self, faces: dict):
        cfg, cs, A, side = self.cfg, self.cfg.cell_mm, self.cfg.arena_mm, self.cfg.inner_side_mm

        def pair(lo_key, hi_key):
            lo, hi = faces.get(lo_key), faces.get(hi_key)
            if lo and hi:
                if abs((hi[0] - lo[0]) - side) <= 100.0:
                    return lo[0], hi[0], "measured"
                if lo[1] >= hi[1]:
                    return lo[0], lo[0] + side, "measured+rule"
                return hi[0] - side, hi[0], "measured+rule"
            if lo:
                return lo[0], lo[0] + side, "measured+rule"
            if hi:
                return hi[0] - side, hi[0], "measured+rule"
            if cfg.use_spec_fallback:
                return (A - side) / 2, (A + side) / 2, "spec"
            return None

        py, px = pair("yb", "yt"), pair("xl", "xr")
        if py is None or px is None:
            return None, "none"
        r0, r1 = int(round(py[0] / cs)), int(round(py[1] / cs))
        c0, c1 = int(round(px[0] / cs)), int(round(px[1] / cs))
        n = self.N
        r0, r1, c0, c1 = max(1, r0), min(n - 1, r1), max(1, c0), min(n - 1, c1)
        if r1 - r0 < 4 or c1 - c0 < 4:
            return None, "none"
        return (r0, r1, c0, c1), f"y:{py[2]} x:{px[2]}"

    def _candidates(self, inner) -> list[list[tuple[int, int]]]:
        n, L = self.N, int(round(self.cfg.obstacle_len_mm / self.cfg.cell_mm))
        s = self.cfg.start_spot_cells
        out = []
        for k in range(1, n - 1):
            out.append([(r, k) for r in range(0, L)])               # bottom wall
            out.append([(r, k) for r in range(n - L, n)])           # top wall
            out.append([(k, c) for c in range(0, L)])               # left wall
            out.append([(k, c) for c in range(n - L, n)])           # right wall
        if inner:
            r0, r1, c0, c1 = inner
            for c in range(c0, c1):
                out.append([(r, c) for r in range(r0 - L, r0)])
                out.append([(r, c) for r in range(r1, r1 + L)])
            for r in range(r0, r1):
                out.append([(r, c) for c in range(c0 - L, c0)])
                out.append([(r, c) for c in range(c1, c1 + L)])
        good = []
        for cells in out:
            if all(0 <= r < n and 0 <= c < n for r, c in cells) and \
                    not any(r < s and c < s for r, c in cells):
                good.append(cells)
        return good

    @staticmethod
    def _touches_parallel(cells, accepted) -> bool:
        cs = set(cells)
        vertical = cells[0][1] == cells[-1][1]
        for other in accepted:
            if (other[0][1] == other[-1][1]) != vertical:
                continue
            for r, c in other:
                nb = ((r, c - 1), (r, c + 1)) if vertical else ((r - 1, c), (r + 1, c))
                if any(x in cs for x in nb):
                    return True
        return False

    def rebuild(self) -> None:
        if self.frozen is not None:
            return
        with self.lock:
            self._interpret()
            self.rebuilds += 1

    def freeze(self) -> np.ndarray:
        if self.frozen is None:
            self.rebuild()
            with self.lock:
                self.frozen = self.binary.copy()
        return self.frozen.copy()

    def current(self) -> np.ndarray:
        with self.lock:
            return (self.frozen if self.frozen is not None else self.binary).copy()

    def display_grid(self) -> np.ndarray:
        """0 = free seen, 0.5 = unknown, 1 = wall (for the live dashboard)."""
        with self.lock:
            g = np.full((self.N, self.N), 0.5, dtype=np.float32)
            g[(self.F > 0) | (self.S > 0)] = 0.12
            g[self.H > 0] = np.maximum(g[self.H > 0], 0.6)
            b = self.frozen if self.frozen is not None else self.binary
            g[b > 0] = 1.0
            return g


class EvidenceGrid:
    """General-purpose log-odds occupancy grid (no arena assumptions)."""
    L_FREE, L_HIT, LIM, THRESH = -0.35, 1.0, 4.0, 0.8

    def __init__(self, cfg: Config):
        self.cfg = cfg
        n = cfg.grid_n
        self.N = n
        self.lo = np.zeros((n, n), dtype=np.float32)
        self.hits = np.zeros((n, n), dtype=np.int32)
        self.seen = np.zeros((n, n), dtype=bool)
        self.frozen: Optional[np.ndarray] = None
        self.rays = 0
        self.lock = threading.Lock()
        # where exactly inside each cell the echoes landed (sub-cell wall position) and when
        self.hsum = np.zeros((n, n, 2), dtype=np.float64)
        self.t_first = np.zeros((n, n), dtype=np.float64)

    CONE = ((0.0, 1.0), (-0.07, 0.92), (0.07, 0.92), (-0.14, 0.8), (0.14, 0.8))   # (angle, reach)

    def add_reading(self, name: str, s: Sample, seg: int, straight: bool) -> None:
        """HC-SR04 model: the first echo is the CLOSEST thing in the cone, so
        the cone (taken narrower than the real +-15 deg) is free up to it."""
        if self.frozen is not None or not straight or s.d is None:
            return
        cfg = self.cfg
        far = s.d > 1800.0                       # long echo: only the near part is trusted
        d = min(s.d, 1700.0)
        sx, sy, a = sensor_pose(cfg, s.x, s.y, s.th, name)
        hx, hy = sx + s.d * math.cos(a), sy + s.d * math.sin(a)
        end = None if far else cell_of(cfg, hx + 25 * math.cos(a), hy + 25 * math.sin(a))
        free = set()
        for da, reach in self.CONE:
            r, stop = 30.0, reach * d - 80.0
            while r < stop:
                c = cell_of(cfg, sx + r * math.cos(a + da), sy + r * math.sin(a + da))
                if c and c != end:
                    free.add(c)
                r += 30.0
        with self.lock:
            for c in free:
                self.lo[c] = max(-self.LIM, self.lo[c] + self.L_FREE)
                self.seen[c] = True
            if end and s.d <= 1200.0:
                self.lo[end] = min(self.LIM, self.lo[end] + self.L_HIT)
                self.hits[end] += 1
                self.seen[end] = True
                self.hsum[end] += (hx, hy)
                if self.t_first[end] == 0.0:
                    self.t_first[end] = s.t
            self.rays += 1

    def add_pose(self, x: float, y: float, path: float) -> None:
        c = cell_of(self.cfg, x, y)
        if c and self.frozen is None:
            with self.lock:
                self.lo[c] = min(self.lo[c], -1.0)
                self.seen[c] = True

    def touch_anchor(self, axis: int, path: float) -> None:
        pass

    def anchor_axis(self, axis: int, delta: float, path_now: float) -> None:
        pass

    def rebuild(self) -> None:
        pass

    def current(self) -> np.ndarray:
        with self.lock:
            if self.frozen is not None:
                return self.frozen.copy()
            return ((self.hits >= 2) & (self.lo >= self.THRESH)).astype(np.uint8)

    def freeze(self) -> np.ndarray:
        if self.frozen is None:
            b = self.current()
            with self.lock:
                self.frozen = b
        return self.frozen.copy()

    def display_grid(self) -> np.ndarray:
        with self.lock:
            p = 1.0 / (1.0 + np.exp(-self.lo))
            p[~self.seen] = 0.5
            return p.astype(np.float32)


# =============================================================================
# 6. NAVIGATION - competition lap (right-hand wall following + homing)
# =============================================================================

class FollowTrack:
    """Book-keeping for the wall currently followed by a side sensor."""

    def __init__(self) -> None:
        self.reset()

    def reset(self, keep_seq: Optional[int] = None) -> None:
        self.present = 0
        self.far = 0
        self.last_present_path: Optional[float] = None
        self.start_path: Optional[float] = None
        self.reset_path: Optional[float] = None
        self.outer = False
        self.not_outer = False
        self.slope: list[tuple[float, float, float]] = []
        if keep_seq is not None:
            self.last_seq = keep_seq
        elif not hasattr(self, "last_seq"):
            self.last_seq = 0


class LapController:
    """One counter-clockwise lap with the outer wall on the RIGHT.

    Reactive rules (they work whatever the pose error is):
      * front face closer than the stop distance -> stop, pivot LEFT  (concave)
      * followed face ends (side echo lost)       -> forward, pivot RIGHT (convex)
    The net number of quarter turns n tells the lap progress (each outer
    corner is +1; going round an obstacle adds +1-1-1+1 = 0).  The lap is
    complete when the robot heads -y (n = 3) and its front sees the start
    wall; it then stops with the front sonar exactly on the start X.
    """
    CONVEX_END_BIAS = -5.0
    OUTER_CONFIRM_MM = 450.0
    ISLAND_MM = 750.0

    def __init__(self, cfg: Config, est: PoseEstimator, sens: SensorBank, mapper, now: float):
        self.cfg, self.est, self.sens, self.mapper = cfg, est, sens, mapper
        A = cfg.arena_mm
        self.A = A
        self.n = 0
        self.seg = 0
        self.state = "FOLLOW"
        self.st: dict = {}
        self.d_ref = cfg.lane_mm - cfg.side_sensor_y_mm
        self.d_ref_left = cfg.lane_mm - cfg.side_sensor_y_mm
        self.f_stop = cfg.lane_mm - cfg.front_sensor_x_mm
        self.clearance = min(cfg.min_clearance_mm, self.f_stop - 8.0)   # hard floor for the envelope
        self.track = FollowTrack()
        self.homing = False
        self.convex_chain = 0
        self.fine_count = 0
        self.done = False
        self.result = ""
        self.status = "Following the outer wall"
        self.axis_fix = {0: (est.x, est.path), 1: (est.y, est.path)}
        self.counts = {"concave": 0, "convex": 0, "outer_fixes": 0, "backups": 0,
                       "heading_fixes": 0, "perp_fixes": 0, "recoveries": 0}
        self.unstick_level, self.unstick_t, self.unstick_path = 0, -1e9, -1e9
        self.lost_count = 0
        self.n_peak = 0
        self.trace: deque = deque(maxlen=31)
        self.ratio_learn = RatioLearner(est)
        self.progress = (now, est.path, est.th)
        self.pivot_sum = 0.0
        self.pivots_since_fix = 0
        self.track_learn_count = 0
        self.max_leg = 0
        self.island = False
        self.lap_complete_flag = False
        self.slip_guard_seq = 0
        self.slip_guard_path = 0.0
        self.just_aligned = False
        self.pose_suspect = False
        self.reanchor_axes: set = set()
        self.log: list[str] = []

    # ------------------------------------------------------------ helpers
    def set_start_reference(self, r0: Optional[float]) -> None:
        """The robot is placed exactly on the X, so the right sonar reading at
        the start IS the lane distance - this removes any side-offset error."""
        if r0 is not None and 25.0 <= r0 <= 260.0:
            self.d_ref = r0
            self._log(f"lane reference from start reading: {r0:.0f} mm")
        else:
            self._log(f"start right reading unusable ({r0}); using configured lane")

    truth_fn: Optional[Callable[[], str]] = None   # simulator only

    def _log(self, text: str) -> None:
        extra = f"  [truth {self.truth_fn()}]" if self.truth_fn else ""
        self.log.append(f"{self.est.path:7.0f}mm est=({self.est.x:5.0f},{self.est.y:5.0f},"
                        f"{math.degrees(self.est.th):6.1f}) {text}{extra}")

    def is_straight(self) -> bool:
        return (not self.pose_suspect and
                self.state in ("FOLLOW", "CONVEX", "BLIND", "STOP", "FINE", "SEEK"))

    def sensor_weights(self, now: float) -> dict:
        main, other = ("left", "right") if self.homing else ("right", "left")
        if self.state == "STOP":
            return {"front": 2.0, main: 2.0, other: 0.3}
        if self.state in ("FINE", "ALIGN"):
            return {"front": 3.0, main: 1.0, other: 0.3}
        if self.state == "PIVOT":
            return {"front": 1.0, "right": 1.0, "left": 1.0}
        if self.state in ("CONVEX", "BLIND"):
            return {main: 2.5, "front": 1.5, other: 0.6}
        f = self.sens.last("front")
        if f is not None and f.d is not None and f.d < self.f_stop + 260.0:
            return {"front": 3.0, main: 1.5, other: 0.5}
        return {main: 2.0, "front": 1.3, other: 1.2}

    def _hold(self, c: float) -> float:
        cfg = self.cfg
        return clamp(cfg.follow_k_phi * wrap(c - self.est.th), -cfg.omega_max, cfg.omega_max)

    def _wall_omega(self, r: float, d_ref: float, c: float, sgn: int) -> float:
        cfg = self.cfg
        phi_d = -sgn * clamp(cfg.follow_k_e * (r - d_ref), -cfg.follow_phi_max, cfg.follow_phi_max)
        phi = wrap(self.est.th - c)
        return clamp(cfg.follow_k_phi * (phi_d - phi), -cfg.omega_max, cfg.omega_max)

    def _front_blind(self) -> bool:
        h = self.sens.hist["front"]
        return len(h) >= 3 and all(x.d is None for x in list(h)[-3:])

    def _boundary_ahead(self) -> float:
        """Distance from the front transducer to the arena's outer wall ahead,
        from the pose estimate (inf if the pose is not trusted)."""
        if self.pose_suspect:
            return float("inf")
        k = nearest_card(self.est.th)
        if abs(wrap(self.est.th - CARD[k])) > 0.3:
            return float("inf")
        return self.A - along(k, self.est.x, self.est.y, self.A) - self.cfg.front_sensor_x_mm

    def _front_check(self, now: float) -> Optional[tuple]:
        """Stop at the face.  Two consecutive pings must agree (one stray
        HC-SR04 echo can never turn the robot), except when very close.
        If the front sensor is silent where the pose says the outer wall is,
        stop anyway (a dead or missed echo must not drive into the wall)."""
        h = self.sens.hist["front"]
        if not h:
            return None
        if self._front_blind() and self._boundary_ahead() < self.f_stop - 10.0:
            self._log("front sensor silent at the outer wall position - stopping there")
            return self._enter_stop(now)
        tv = self.sens.front.value(now, self.est.path, self.est.th)
        if tv is not None and tv <= self.f_stop - 4.0:
            return self._enter_stop(now)             # remembered wall reached (echo missing or garbage)
        last = h[-1]
        if last.d is None or now - last.t > 0.25 or last.d - self.f_stop > 3.0:
            return None
        prev = h[-2] if len(h) >= 2 else None
        confirmed = prev is not None and prev.d is not None and prev.d - self.f_stop < 45.0 \
            and last.t - prev.t < 0.4
        if confirmed or last.d < 0.6 * self.f_stop:
            return self._enter_stop(now)
        return None

    def _speed_for_front(self, now: float, v: float) -> float:
        f = self.sens.front.value(now, self.est.path, self.est.th, 1.2)
        if f is not None:
            v = min(v, self.cfg.approach_min_mm_s + self.cfg.approach_gain * max(0.0, f - self.f_stop))
        elif self._front_blind() and self._boundary_ahead() < 2000.0:
            # the end wall should echo by now: no echo = do not rush
            v = min(v, self.cfg.approach_min_mm_s + 0.5 * max(0.0, self._boundary_ahead() - self.f_stop))
        return v

    def _set_perp(self, k: int, p: float, side_right: bool, gain: float) -> int:
        A = self.A
        if side_right:
            axis, value = (1, 0, 1, 0)[k], (p, A - p, A - p, p)[k]
        else:
            axis, value = (1, 0, 1, 0)[k], (A - p, p, p, A - p)[k]
        self.est.set_axis(axis, value, gain)
        return axis

    def _perp_est(self, k: int, side_right: bool) -> float:
        x, y, A = self.est.x, self.est.y, self.A
        return perp_right(k, x, y, A) if side_right else (A - y, x, y, A - x)[k]

    def _following_outer(self, k: int) -> bool:
        return self.track.outer or self._perp_est(k, not self.homing) < self.cfg.lane_mm + 130.0

    # ------------------------------------------------------------ tracking
    def _track_sample(self, s: Sample, d_ref: float, k: int, sgn: int) -> None:
        tr = self.track
        hi = d_ref + 90.0
        if s.d is None or s.d > hi:
            tr.far += 1
            tr.slope.clear()
            return
        tr.far = 0
        if tr.present == 0 or tr.start_path is None:
            tr.start_path = s.path
        tr.present += 1
        tr.last_present_path = s.path
        if s.d < d_ref - 60.0:
            tr.slope.clear()
            return
        c = CARD[k]
        phi = wrap(s.th - c)
        side_right = sgn > 0
        # A face followed for more than an obstacle length can only be an
        # outer wall: that confirms the wall without trusting the pose.
        if s.path - tr.start_path >= self.OUTER_CONFIRM_MM and not tr.outer and not tr.not_outer:
            tr.outer = True
            self._log("followed face longer than any obstacle -> outer wall")
            if not side_right:
                pass
            elif self.pose_suspect or abs(self._perp_est(k, True) - (s.d + self.cfg.side_sensor_y_mm)) <= 350.0:
                leg = k + (4 if (k == 0 and self.max_leg >= 3) else 0)
                if leg != self.n:
                    self._log(f"lap counter resynchronised {self.n} -> {leg}")
                    self.n = leg
                    self.n_peak = leg
                self.max_leg = max(self.max_leg, leg)
                if leg >= 4:
                    self.lap_complete_flag = True
        if tr.not_outer and side_right and s.path - tr.start_path >= self.ISLAND_MM:
            self.island = True
        if abs(phi) < 0.26:
            p_meas = s.d * math.cos(phi) + self.cfg.side_sensor_y_mm
            p_est = self._perp_est(k, side_right)
            axis = (1, 0, 1, 0)[k]
            if tr.outer and self.pose_suspect and side_right:
                self._set_perp(k, p_meas, side_right, 1.0)
                self.mapper.touch_anchor(axis, self.est.path)       # no spreading of a recovery jump
                if axis not in self.reanchor_axes:
                    self._log(f"pose re-anchored on the outer wall (axis {'xy'[axis]})")
                self.reanchor_axes.add(axis)
                if self.reanchor_axes >= {0, 1}:
                    self.pose_suspect = False
                    self._log("both axes re-anchored - mapping resumed")
            elif tr.outer and abs(p_est - p_meas) > 350.0:
                tr.outer = False             # impossible jump: this is not an outer wall
                tr.not_outer = True
                self._log("long face is NOT consistent with an outer wall - ignored")
                axis = None
            elif tr.outer and abs(p_est - p_meas) > 30.0:
                before = self.est.x if axis == 0 else self.est.y
                self._set_perp(k, p_meas, side_right, 1.0)
                delta = (self.est.x if axis == 0 else self.est.y) - before
                self.mapper.anchor_axis(axis, delta, self.est.path)
                self._log(f"outer wall (side) fix axis {'xy'[axis]} by {delta:+.0f} mm")
                self.counts["outer_fixes"] += 1
            elif tr.outer or (p_est < self.cfg.lane_mm + 130.0 and abs(p_est - p_meas) < 130.0):
                self._set_perp(k, p_meas, side_right, 0.35)
                self.mapper.touch_anchor(axis, self.est.path)
                self.counts["perp_fixes"] += 1
            else:
                axis = None
            if axis is not None:
                self.axis_fix[axis] = (self.est.x if axis == 0 else self.est.y, self.est.path)
        # heading from the wall trend (all arena walls are axis-aligned)
        tr.slope.append((s.path, s.d, phi))
        quick = self.pivots_since_fix > 0            # right after pivots: correct early
        need_n, need_span = (6, 55.0) if quick else (8, 80.0)
        if len(tr.slope) >= need_n and tr.slope[-1][0] - tr.slope[0][0] >= need_span:
            P = np.array(tr.slope)
            pv, dv = P[:, 0] - P[:, 0].mean(), P[:, 1] - P[:, 1].mean()
            var = float((pv * pv).sum())
            if var > 1e-6:
                m = float((pv * dv).sum()) / var
                resid = dv - m * pv
                if float(np.sqrt((resid * resid).mean())) < 4.0 and abs(m) < 0.5:
                    phi_meas = sgn * math.atan(m)
                    bias = float(P[:, 2].mean()) - phi_meas
                    pm = float(P[:, 0].mean())
                    if self.pivots_since_fix > 0:
                        self._heading_fix(bias, "wall trend")
                        self.ratio_learn.reset()
                        self.ratio_learn.fix(bias, clamp(bias, -0.40, 0.40), pm)
                    else:
                        applied = clamp(0.5 * bias, -0.06, 0.06)
                        self.est.nudge_heading(-applied)
                        self.ratio_learn.fix(bias, applied, pm)     # straight driving: wheel-size ratio
                    self.counts["heading_fixes"] += 1
            tr.slope = tr.slope[-3:]

    def _suspect_pose(self) -> None:
        """After a recovery the pose may be far off: stop mapping (and do not
        trust it for the finish) until outer walls have re-anchored x and y."""
        if not self.pose_suspect:
            self.pose_suspect = True
            self.reanchor_axes = set()
            self._log("pose marked uncertain - mapping paused until an outer wall re-anchors it")

    def _heading_fix(self, bias: float, source: str) -> None:
        """bias = estimated - true heading, measured after one or more pivots.
        Corrects the heading and learns the pivot skid (effective track)."""
        tot = self.pivot_sum
        if abs(tot) >= 1.2:
            ratio = 1.0 / max(0.5, 1.0 - bias / tot)
            if 0.8 < ratio < 1.35:
                gain = 0.8 if self.track_learn_count < 2 else 0.5
                self.track_learn_count += 1
                self.est.track_mult = clamp(self.est.track_mult * (1.0 + gain * (ratio - 1.0)), 0.85, 1.45)
        self.est.nudge_heading(-clamp(bias, -0.40, 0.40))
        self._log(f"heading error {math.degrees(bias):+.1f} deg after {self.pivots_since_fix} "
                  f"pivot(s) ({source}) -> track x{self.est.track_mult:.3f}")
        self.pivot_sum = 0.0
        self.pivots_since_fix = 0
        self.counts["heading_fixes"] += 1

    def _consume_side(self, side: str, d_ref: float, k: int, sgn: int) -> list[Sample]:
        new = self.sens.since(side, self.track.last_seq)
        for s in new:
            self.track.last_seq = s.seq
            self._track_sample(s, d_ref, k, sgn)
        return new

    def _last_seq(self, side: str) -> int:
        s = self.sens.last(side)
        return s.seq if s else 0

    # ------------------------------------------------------------- states
    def step(self, now: float, t_run: float) -> tuple[float, float]:
        if self.done:
            return 0.0, 0.0
        if t_run >= self.cfg.run_limit_s:
            self.finish("TIME_LIMIT")
            return 0.0, 0.0
        if not self.trace or now - self.trace[-1][0] >= 1.0:
            self.trace.append((now, self.est.x, self.est.y))
            if len(self.trace) == self.trace.maxlen and self.state not in ("FINE",):
                far = max(math.hypot(x - self.est.x, y - self.est.y) for _, x, y in self.trace)
                if far < 280.0:
                    self.trace.clear()
                    self.unstick(now, "no real progress for 30 s", min_level=3)
        out = self._stuck_check(now)
        if out is not None:
            return out
        return getattr(self, "_st_" + self.state.lower())(now)

    # ------------------------------------------------------------ recovery
    def unstick(self, now: float, why: str, min_level: int = 1) -> None:
        """Escalating recovery.  Level 1: back off and retry the same move.
        Level 2: back off, re-align on a face (absolute heading).  Level 3+:
        back off, turn 90 deg (alternating right / left) and cross to the next
        face, then follow it - the lap counter re-synchronises on the next
        long outer wall.  A recovery that did not help escalates."""
        if self.done:
            return
        recent = now - self.unstick_t < 12.0 and abs(self.est.path - self.unstick_path) < 300.0
        lvl = max(min_level, self.unstick_level + 1 if recent else 1)
        self.unstick_level, self.unstick_t, self.unstick_path = lvl, now, self.est.path
        self.counts["recoveries"] += 1
        self._log(f"RECOVERY level {lvl}: {why} (in {self.state})")
        self.status = f"Recovering: {why}"
        was_backup = self.state == "BACKUP"
        if lvl == 1:
            if self.state in ("BACKUP", "STOP", "ESCAPE"):
                ret = ("FOLLOW", {})
            else:
                ret = (self.state, dict(self.st))
            dist = 50.0
        elif lvl == 2:
            self._suspect_pose()
            ret, dist = ("ALIGN", {}), 90.0
        else:
            self._suspect_pose()
            ret, dist = ("ESCAPE", {"q": -1 if lvl % 2 == 1 else 1}), 120.0
        self.st_backup_return = ret
        self.progress = (now, self.est.path, self.est.th)
        if was_backup and lvl >= 2:          # backing up is itself blocked: turn right here
            self._resume_after_backup(now)
            return
        self.state = "BACKUP"
        self.st = {"start": self.est.path, "t0": now, "dist": dist}

    def finish(self, why: str) -> None:
        if not self.done:
            self.done = True
            self.result = why
            self.status = f"Finished: {why}"
            self._log(f"FINISH {why} at ({self.est.x:.0f},{self.est.y:.0f})")

    def _slip_stuck(self) -> bool:
        """Wheels turning but no range changing = pushing against something.
        (A real wall contact can let the wheels spin, so encoder progress
        alone cannot detect it.)"""
        if self.state not in ("FOLLOW", "BLIND", "CONVEX", "SEEK"):
            return False
        path = self.est.path
        if path - self.slip_guard_path < 260.0:
            return False
        spans = {}
        for name in SENSORS:
            vals = [x.d for x in self.sens.hist[name]
                    if x.path >= path - 240.0 and x.seq > self.slip_guard_seq and x.d is not None]
            if len(vals) >= 2:
                spans[name] = max(vals) - min(vals)
        # the front range MUST shrink when the robot really moves forward;
        # pushing against something means it is close and constant
        fr = [x.d for x in self.sens.hist["front"]
              if x.path >= path - 240.0 and x.seq > self.slip_guard_seq and x.d is not None]
        if len(fr) >= 4 and max(fr) < 400.0 and spans["front"] < 25.0 and \
                all(v < 25.0 for v in spans.values()):
            self.slip_guard_seq = self.sens.seq
            self.slip_guard_path = path
            return True
        return False

    def _silent(self) -> bool:
        """No echo at all for a while: heading is badly off (all walls oblique)."""
        if self.state not in ("FOLLOW", "BLIND", "CONVEX", "SEEK"):
            return False
        recent = sorted((x for n in SENSORS for x in self.sens.hist[n] if x.seq > self.slip_guard_seq),
                        key=lambda x: x.seq)[-12:]
        if len(recent) < 12 or any(x.d is not None for x in recent):
            return False
        if recent[-1].path - recent[0].path < 120.0:
            return False
        self.slip_guard_seq = self.sens.seq
        return True

    def _stuck_check(self, now: float) -> Optional[tuple]:
        slip, silent = self._slip_stuck(), self._silent()
        if slip or silent:
            self.counts["backups"] += 1
            self.unstick(now, "no echo from any sensor" if silent else
                         "wheels turning but no range changing", min_level=2)
            return self._st_backup(now) if self.state == "BACKUP" else (0.0, 0.0)
        t0, p0, th0 = self.progress
        moved = self.est.path - p0 > 8.0 or abs(wrap(self.est.th - th0)) > 0.05
        if moved or self.state in ("STOP", "BACKUP"):
            self.progress = (now, self.est.path, self.est.th)
            return None
        if now - t0 > 2.2:
            self.counts["backups"] += 1
            self.unstick(now, f"no wheel progress in {self.state}")
            return self._st_backup(now) if self.state == "BACKUP" else (0.0, 0.0)
        return None

    def _st_backup(self, now: float) -> tuple:
        if self.est.path - self.st["start"] >= self.st.get("dist", 45.0) or now - self.st["t0"] > 2.5:
            return self._resume_after_backup(now)
        return -self.cfg.creep_mm_s * 1.5, 0.0

    def _resume_after_backup(self, now: float) -> tuple:
        state, st = self.st_backup_return
        self.progress = (now, self.est.path, self.est.th)
        if state == "ALIGN":
            return self._enter_align(now, 45.0, "LAP")
        if state == "ESCAPE":
            self._log(f"escape: turning {'left' if st['q'] > 0 else 'right'} and crossing to the next face")
            return self._enter_pivot(now, st["q"], "SEEK")
        self.state, self.st = state, st
        if state == "PIVOT":
            self.st["t0"] = now
            self.st["settle"] = None
        elif state == "STOP":
            return self._enter_stop(now)
        self.track.reset(self._last_seq("left" if self.homing else "right"))
        return 0.0, 0.0

    def _st_follow(self, now: float) -> tuple:
        cfg = self.cfg
        k = self.n % 4
        c = CARD[k]
        stop = self._front_check(now)
        if stop:
            return stop
        v = self._speed_for_front(now, cfg.cruise_mm_s)
        side, sgn, d_ref = (("left", -1, self.d_ref_left) if self.homing else ("right", 1, self.d_ref))
        self._consume_side(side, d_ref, k, sgn)
        tr = self.track
        if self.lap_complete_flag:
            self.lap_complete_flag = False
            if (not self.homing and k == 0 and self.est.x > self.cfg.home_box_mm
                    and self.est.y < 400.0 and self._start_wall_clear(self.est.x)):
                # lap done but already past the X: turn round and follow the start
                # wall (now on the LEFT) back to the start corner
                self._log("lap complete past the start X - turning round, homing along the start wall")
                self.homing = True
                return self._enter_pivot(now, +2, "FOLLOW")
            self.finish("LAP_COMPLETE")
            return 0.0, 0.0
        if tr.reset_path is None:
            tr.reset_path = self.est.path
        last_seen = max(tr.reset_path, tr.last_present_path or 0.0)
        if tr.present >= 6:
            self.lost_count = 0
        if not self.homing and self.est.path - last_seen > 600.0:
            self.counts["backups"] += 1
            self.lost_count += 1
            self._suspect_pose()
            tr.reset_path = self.est.path
            if self.lost_count >= 2:
                # re-aligning did not bring the wall back: go and get it
                self._log("no wall on the right again - turning right to find it")
                self.lost_count = 0
                return self._enter_pivot(now, -1, "SEEK")
            self._log("no wall on the right for 600 mm - re-aligning")
            self.st_backup_return = ("ALIGN", {})
            self.state, self.st = "BACKUP", {"start": self.est.path, "t0": now}
            return -self.cfg.creep_mm_s * 1.5, 0.0
        if self.island:
            self.island = False
            self._log("following the INNER square by mistake - breaking away to the outer wall")
            return self._enter_pivot(now, +1, "SEEK")
        if not self.homing and tr.present >= 3 and tr.last_present_path is not None:
            outer = self._following_outer(k)
            need, gap = (6, 120.0) if outer else (2, 25.0)
            if tr.far >= need and self.est.path - tr.last_present_path >= gap:
                return self._enter_convex(now)
        r = self.sens.robust(side, now, 0.45)
        if r is not None and r < d_ref + 90.0:
            if tr.present >= 2:
                self.convex_chain = 0
            w = self._wall_omega(r, d_ref, c, sgn)
        else:
            w = self._hold(c)
        # something close on the OTHER side (not the followed wall): ease away and slow down
        o = self.sens.robust("right" if side == "left" else "left", now, 0.45)
        if o is not None and o < 75.0:
            v = min(v, self.cfg.approach_min_mm_s)
            w = clamp(w - sgn * 0.012 * (75.0 - o), -self.cfg.omega_max, self.cfg.omega_max)
        self.status = ("Homing along the start wall" if self.homing else
                       f"Following {'outer wall' if self._following_outer(k) else 'obstacle face'}"
                       f" (heading {('+x', '+y', '-x', '-y')[k]})")
        return v, w

    def _enter_stop(self, now: float) -> tuple:
        resume = self.state if self.state in ("FOLLOW", "BLIND", "CONVEX", "SEEK") else "FOLLOW"
        self.state = "STOP"
        self.st = {"settle": now + 0.22, "t0": now, "resume": resume}
        self.status = "Face ahead - stopping"
        return 0.0, 0.0

    def _st_stop(self, now: float) -> tuple:
        if now < self.st["settle"]:
            return 0.0, 0.0
        f = self.sens.median_after("front", self.st["settle"], 3)
        tv = self.sens.front.value(now, self.est.path, self.est.th, 3.0)
        if f is None:
            if now - self.st["settle"] < 1.0:
                return 0.0, 0.0
            f = self.f_stop
        if not self.homing and now - self.st["settle"] < 0.9 and \
                len([x for x in self.sens.hist["right"] if x.t >= self.st["settle"]]) < 3:
            return 0.0, 0.0                    # wait for 3 fresh right pings: is the right side open?
        if tv is not None and f > tv + 60.0:
            f = tv                       # a sudden "far" (near-field garbage) - the wall is still there
        if self.pivots_since_fix >= 1 and not self.just_aligned and f < self.f_stop + 40.0:
            return self._enter_align(now, 22.0, "DECIDE")
        self.just_aligned = False
        if f > self.f_stop + 60.0:          # the face was a false echo - carry on
            self._log(f"stop cancelled, front now {f:.0f} mm")
            self.state, self.st = self.st.get("resume", "FOLLOW"), {}
            if self.state == "BLIND":
                self.st = {"start": self.est.path, "ok": 0}
            elif self.state == "CONVEX":
                self.state = "FOLLOW"
            return 0.0, 0.0
        return self._decide_at_face(now, f)

    def _front_fix(self, k: int, f: float) -> None:
        cfg, est, A = self.cfg, self.est, self.A
        axis = axis_of(k)
        s_true = A - cfg.front_sensor_x_mm - f
        value = (s_true, s_true, A - s_true, A - s_true)[k]
        old = est.x if axis == 0 else est.y
        v0, p0 = self.axis_fix[axis]
        odo, true = abs(old - v0), abs(value - v0)
        if odo > 1500.0 and est.path - p0 < 1.6 * odo:
            ratio = true / odo
            if 0.92 < ratio < 1.08:
                est.scale = clamp(est.scale * (1.0 + 0.6 * (ratio - 1.0)), 0.9, 1.1)
                self._log(f"odometry scale -> {est.scale:.4f}")
        delta = value - old
        if abs(delta) < 320.0:
            est.set_axis(axis, value, 1.0)
            self.mapper.anchor_axis(axis, delta, est.path)
            self.counts["outer_fixes"] += 1
            self._log(f"outer wall fix axis {'xy'[axis]} by {delta:+.0f} mm")
        self.axis_fix[axis] = (est.x if axis == 0 else est.y, est.path)

    def _decide_at_face(self, now: float, f: float) -> tuple:
        cfg, est, A = self.cfg, self.est, self.A
        k = self.n % 4
        s_hit = along(k, est.x, est.y, A) + cfg.front_sensor_x_mm + f
        home_leg = self.n >= 3 and k == 3 and est.path > 4000.0 and not self.pose_suspect
        end_wall = s_hit > A - (200.0 if (home_leg or self.homing) else 150.0)
        if end_wall and not self.pose_suspect:
            self._front_fix(k, f)
        if self.homing:
            near = est.x <= cfg.home_box_mm + 250.0 and est.y <= cfg.home_box_mm + 250.0
            if end_wall and near:
                return self._finish_with_alignment(now, f)
            # any other face while homing: something unmapped is in the way - stop safely here
            self._log(f"face while homing, {math.hypot(est.x - cfg.lane_mm, est.y - cfg.lane_mm):.0f} mm "
                      "from the X - stopping")
            self.finish("LAP_COMPLETE")
            return 0.0, 0.0
        if home_leg and end_wall:
            if est.x <= cfg.home_box_mm:
                return self._finish_with_alignment(now, f)
            self._log("start wall reached away from the X - homing along it")
            self.homing = True
            return self._enter_pivot(now, -1, "FOLLOW")
        if self.n >= 4 and end_wall and est.x < 600.0 and est.y < 600.0:
            return self._finish_with_alignment(now, f)
        self.fine_count = 0
        if not end_wall and self._right_open_here(now):
            # right-hand rule: right before left.  The side wall ended just before
            # this face (too close for the convex detector) - the way on is RIGHT.
            self.counts["convex"] += 1
            self._log(f"face ahead f={f:.0f} but the RIGHT side is open - turning right")
            return self._enter_pivot(now, -1, "BLIND")
        if end_wall:
            self.max_leg = max(self.max_leg, self.n + 1)
        self.counts["concave"] += 1
        self.convex_chain = 0
        self._log(f"concave stop f={f:.0f} {'(outer wall)' if end_wall else '(obstacle face)'}")
        return self._enter_pivot(now, +1, "FOLLOW")

    def _start_wall_clear(self, x_mm: float) -> bool:
        """No mapped obstacle attached to the start wall between the start corner and x_mm."""
        cs = self.cfg.cell_mm
        for cells in getattr(self.mapper, "obstacles", []):
            for r, c in cells:
                if r * cs < 500.0 and c * cs < x_mm + 100.0:
                    return False
        return True

    def _right_open_here(self, now: float) -> bool:
        """Stopped at a face: is there a passage on the RIGHT?  Needs every fresh
        right ping (>= 3, robot standing still) to be far or silent, AND the
        followed wall to have been lost already while approaching."""
        if self.homing:
            return False
        t0 = self.st.get("settle", now)
        fresh = [x for x in self.sens.hist["right"] if x.t >= t0]
        if len(fresh) < 3:
            return False
        lim = max(self.d_ref + 200.0, 300.0)
        if not all(x.d is None or x.d > lim for x in fresh):
            return False
        if sum(1 for x in fresh if x.d is not None) == 0 and self.track.far < 2:
            return False                      # silent only (oblique?) and no earlier evidence
        before = [x for x in list(self.sens.hist["right"]) if x.t < t0][-3:]
        return self.track.far >= 2 or (len(before) >= 2 and all(x.d is None or x.d > lim for x in before))

    def _finish_with_alignment(self, now: float, f: float) -> tuple:
        err = f - self.f_stop
        if abs(err) <= 5.0 or self.fine_count >= 3:
            self.finish("HOME")
            return 0.0, 0.0
        self.fine_count += 1
        self.state = "FINE"
        self.st = {"target": self.est.path + abs(err), "dir": 1.0 if err > 0 else -1.0, "t0": now}
        self.status = f"Final alignment {err:+.0f} mm"
        return 0.0, 0.0

    def _st_fine(self, now: float) -> tuple:
        if self.est.path >= self.st["target"] or now - self.st["t0"] > 4.0:
            return self._enter_stop(now)
        return self.st["dir"] * self.cfg.creep_mm_s, self._hold(CARD[self.n % 4])

    def _enter_pivot(self, now: float, quarter: int, then: str) -> tuple:
        self.n += quarter
        self.n_peak = max(self.n_peak, self.n)
        if self.n <= self.n_peak - 4 and not self.homing:
            # four net right turns: going round something clockwise = an island
            self._log("four net right turns - circling an island, breaking away")
            self.island = True
            self.n_peak = self.n
        self.seg += 1
        self.state = "PIVOT"
        self.st = {"target": CARD[self.n % 4], "t0": now, "settle": None, "then": then,
                   "delta": quarter * math.pi / 2}
        self.status = f"Pivot {'left' if quarter > 0 else 'right'}"
        return 0.0, 0.0

    def _st_pivot(self, now: float) -> tuple:
        cfg, st = self.cfg, self.st
        err = wrap(st["target"] - self.est.th)
        if abs(err) <= math.radians(cfg.pivot_tol_deg):
            if st["settle"] is None:
                st["settle"] = now
            if now - st["settle"] >= 0.12:
                return self._after_pivot(now)
            return 0.0, 0.0
        if st["settle"] is not None and abs(err) <= math.radians(cfg.pivot_tol_deg + 1.5):
            if now - st["settle"] >= 0.12:
                return self._after_pivot(now)
            return 0.0, 0.0
        st["settle"] = None
        if now - st["t0"] > 7.0:
            self._log("pivot timeout - accepting heading")
            return self._after_pivot(now)
        w = math.copysign(clamp(cfg.pivot_gain * abs(err), cfg.pivot_rate_min, cfg.pivot_rate_max), err)
        return 0.0, w

    def _after_pivot(self, now: float) -> tuple:
        then = self.st["then"]
        self.pivot_sum += self.st["delta"]
        self.pivots_since_fix += 1
        side = "left" if self.homing else "right"
        self.track.reset(self._last_seq(side))
        self.progress = (now, self.est.path, self.est.th)
        if then == "BLIND":
            self.state = "BLIND"
            self.st = {"start": self.est.path, "ok": 0}
        elif then == "SEEK":
            self.state = "SEEK"
            self.st = {"start": self.est.path}
        else:
            self.state = "FOLLOW"
            self.st = {}
        return 0.0, 0.0

    def _enter_convex(self, now: float) -> tuple:
        tr = self.track
        target = (tr.last_present_path + self.CONVEX_END_BIAS + self.cfg.side_sensor_x_mm
                  + self.cfg.lane_mm)
        self.state = "CONVEX"
        self.st = {"target": target, "ok": 0}
        self.counts["convex"] += 1
        self.status = "Face ended - rounding the corner"
        self._log("convex corner")
        return self._st_convex(now)

    def _st_convex(self, now: float) -> tuple:
        f = self.sens.fresh("front", now, 0.25)
        if f is not None and f - self.f_stop <= 3.0:
            # right side is open and a face is ahead: this is a narrow passage
            # (e.g. 300 mm between obstacles) - the right turn has priority.
            self._log(f"face ahead while rounding (f={f:.0f}) - turning right now")
            return self._enter_pivot(now, -1, "BLIND")
        c = CARD[self.n % 4]
        for s in self._consume_new_right():
            self.st["ok"] = self.st["ok"] + 1 if (s.d is not None and s.d <= self.d_ref + 90.0) else 0
        if self.st["ok"] >= 2:              # it was only a gap - keep following
            self._log("convex cancelled - face continues")
            self.track.present = 3
            self.track.far = 0
            self.track.last_present_path = self.est.path
            self.state, self.st = "FOLLOW", {}
            return self._st_follow(now)
        if self.est.path >= self.st["target"]:
            return self._enter_pivot(now, -1, "BLIND")
        return self._speed_for_front(now, 0.9 * self.cfg.cruise_mm_s), self._hold(c)

    def _enter_align(self, now: float, span_deg: float, then: str) -> tuple:
        """Sweep the front sonar across a face: the shortest echo is the
        perpendicular direction, which is an absolute heading fix."""
        self.seg += 1
        self.state = "ALIGN"
        self.st = {"phase": "start", "center": self.est.th, "span": math.radians(span_deg),
                   "then": then, "seq": self.sens.seq, "t0": now, "settle": None}
        self.status = "Aligning on the face (sonar sweep)"
        return 0.0, 0.0

    def _st_align(self, now: float) -> tuple:
        st, cfg = self.st, self.cfg
        rel = wrap(self.est.th - st["center"])
        if now - st["t0"] > 7.0:
            return self._align_done(now, None)
        if st["phase"] == "start":
            err = -st["span"] - rel
            if abs(err) < math.radians(2.0):
                st["phase"], st["seq"] = "sweep", self.sens.seq
                return 0.0, 0.0
            return 0.0, math.copysign(clamp(cfg.pivot_gain * abs(err), cfg.pivot_rate_min, 1.2), err)
        if st["phase"] == "sweep":
            if rel < st["span"]:
                return 0.0, 0.5
            pts = [(wrap(x.th - st["center"]), x.d) for x in self.sens.hist["front"]
                   if x.seq > st["seq"] and x.d is not None and x.d < 1500.0]
            if len(pts) < 3:
                return self._align_done(now, None)
            dmin = min(d for _, d in pts)
            good = [r for r, d in pts if d <= dmin + 6.0]
            st["target"] = wrap(st["center"] + 0.5 * (min(good) + max(good)))
            st["phase"] = "best"
            return 0.0, 0.0
        err = wrap(st["target"] - self.est.th)
        if abs(err) <= math.radians(1.5):
            st["settle"] = st["settle"] or now
            if now - st["settle"] >= 0.12:
                k = nearest_card(self.est.th)
                bias = wrap(self.est.th - CARD[k])
                return self._align_done(now, bias if abs(bias) < math.radians(35.0) else None)
            return 0.0, 0.0
        st["settle"] = None
        return 0.0, math.copysign(clamp(cfg.pivot_gain * abs(err), cfg.pivot_rate_min, 1.0), err)

    def _align_done(self, now: float, bias: Optional[float]) -> tuple:
        if bias is not None:
            self._heading_fix(bias, "sonar sweep")
        then = self.st["then"]
        self.track.reset(self._last_seq("left" if self.homing else "right"))
        self.progress = (now, self.est.path, self.est.th)
        if then == "DECIDE":
            self.just_aligned = True
            return self._enter_stop(now)
        return self._enter_pivot(now, 0, "FOLLOW")      # face the lap direction again

    def _st_seek(self, now: float) -> tuple:
        """Drive straight across the corridor until a face is ahead."""
        stop = self._front_check(now)
        if stop:
            return stop
        self.status = "Crossing to the next face"
        if self.est.path - self.st.get("start", self.est.path) > 3200.0:
            self.unstick(now, "crossed 3.2 m without meeting a face", min_level=2)
            return 0.0, 0.0
        return self._speed_for_front(now, self.cfg.cruise_mm_s), self._hold(CARD[self.n % 4])

    def _consume_new_right(self) -> list[Sample]:
        new = self.sens.since("right", self.track.last_seq)
        if new:
            self.track.last_seq = new[-1].seq
        return new

    def _st_blind(self, now: float) -> tuple:
        cfg = self.cfg
        stop = self._front_check(now)
        if stop:
            return stop
        c = CARD[self.n % 4]
        for s in self._consume_new_right():
            ok = s.d is not None and self.d_ref - 60.0 <= s.d <= self.d_ref + 90.0
            self.st["ok"] = self.st["ok"] + 1 if ok else 0
            if ok:
                self.track.last_present_path = s.path
        if self.st["ok"] >= 2:
            self.track.present = 2
            self.track.far = 0
            self.state, self.st = "FOLLOW", {}
            return self._st_follow(now)
        if self.est.path - self.st["start"] > cfg.lane_mm + 250.0:
            if self.convex_chain < 2:
                self.convex_chain += 1
                self._log("face not re-acquired - assuming a 100 mm obstacle end")
                return self._enter_pivot(now, -1, "BLIND")
            self.state, self.st = "FOLLOW", {}
            return self._st_follow(now)
        self.status = "Rounding the corner"
        return self._speed_for_front(now, 0.85 * cfg.cruise_mm_s), self._hold(c)
# =============================================================================
# 7. NAVIGATION - general-purpose mapping (menu 2): any room, square moves only
# =============================================================================
#
# The robot only ever drives STRAIGHT and turns exactly 90 degrees, like the
# competition lap.  Position is kept on the grid axes only ("cardinal
# odometry"): while it drives along axis k the distance travelled is added to
# that axis and nothing else, so there is no heading trigonometry in the map.
# Echoes are only used while the robot is square to the walls, and each one is
# drawn straight along an axis.  The map is what the sonars saw again and
# again - single stray echoes never show.

UNIT = ((1, 0), (0, 1), (-1, 0), (0, -1))       # +x, +y, -x, -y


def _nbr_count(m: np.ndarray) -> np.ndarray:
    """Number of 8-neighbours that are True."""
    p = np.pad(m.astype(np.int8), 1)
    n = m.shape
    out = np.zeros(n, dtype=np.int8)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                out += p[1 + dr:1 + dr + n[0], 1 + dc:1 + dc + n[1]]
    return out


def grid_bfs(passable: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """4-connected breadth-first distance (steps) from start; -1 = unreachable."""
    n0, n1 = passable.shape
    dist = np.full(passable.shape, -1, dtype=np.int32)
    front = np.zeros(passable.shape, dtype=bool)
    front[start] = True
    dist[start] = 0
    d = 0
    while front.any():
        d += 1
        p = np.pad(front, 1)
        nb = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
        front = nb & passable & (dist < 0)
        dist[front] = d
    return dist


def bfs_path(dist: np.ndarray, goal: tuple[int, int]) -> Optional[list[tuple[int, int]]]:
    """Back-track from goal to the BFS start, keeping the same direction as
    long as possible (fewest 90 degree turns)."""
    if dist[goal] < 0:
        return None
    path = [goal]
    r, c = goal
    n0, n1 = dist.shape
    last = None
    while dist[r, c] > 0:
        opts = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < n0 and 0 <= cc < n1 and dist[rr, cc] == dist[r, c] - 1:
                opts.append((0 if (dr, dc) == last else 1, (dr, dc), rr, cc))
        if not opts:
            return None
        opts.sort()
        _, last, r, c = opts[0]
        path.append((r, c))
    path.reverse()
    return path


class RoomMap:
    """Log-odds OCCUPANCY GRID for menu 2 (the old program's map style:
    black = occupied, grey = unknown, white = seen free).  Each echo frees its
    beam and adds occupancy evidence at the echo; the controller supplies the
    grid pose, and echoes are only used while the robot is square to the walls."""

    L_FREE = -0.30
    L_HIT = 1.10
    LIM = 4.0
    HIT_MAX = 1500.0          # echoes further than this only free space, never mark a wall
    FREE_MAX = 2000.0
    CONE = ((0.0, 1.0), (-0.12, 0.9), (0.12, 0.9))   # (sideways spread per mm, reach)

    def __init__(self, cfg: Config):
        self.cfg = cfg
        n = self.N = cfg.grid_n
        self.lo = np.zeros((n, n), dtype=np.float32)
        self.hits = np.zeros((n, n), dtype=np.int32)
        self.free = np.zeros((n, n), dtype=np.int32)
        self.visited = np.zeros((n, n), dtype=bool)
        self.frozen: Optional[np.ndarray] = None
        self.frozen_prob: Optional[np.ndarray] = None
        self.lock = threading.Lock()
        self.pose_at: Optional[Callable[[float], Optional[tuple]]] = None
        self.rays = 0
        self.hist: dict = {n: deque(maxlen=3) for n in SENSORS}
        self.last_pose: dict = {}
        self.inner, self.inner_source, self.obstacles, self.faces = None, "n/a", [], {}

    def _cell(self, x: float, y: float) -> Optional[tuple[int, int]]:
        return cell_of(self.cfg, x, y)

    # ---- run_controller interface ----
    def add_pose(self, x: float, y: float, path: float) -> None:
        pass                                 # visited cells come from the grid pose (mark_visited)

    def mark_visited(self, gx: float, gy: float) -> None:
        c = self._cell(gx, gy)
        if c is not None:
            with self.lock:
                self.visited[c] = True
                self.lo[c] = min(self.lo[c], -2.0)

    def add_reading(self, name: str, s: Sample, seg: int, straight: bool) -> None:
        if self.frozen is not None or not straight or self.pose_at is None:
            return
        pose = self.pose_at(s.t)
        if pose is None:
            return
        gx, gy, k = pose
        if abs(wrap(s.th - CARD[k])) > math.radians(8.0):     # not square to the walls
            self.hist[name].clear()
            return
        if s.d is None:
            return
        prev = self.last_pose.get(name)
        if prev is not None:
            moved = abs(gx - prev[0]) + abs(gy - prev[1])
            if prev[2] != k or moved > 80.0:
                self.hist[name].clear()
            elif moved < 15.0:
                return                        # same spot again: no extra evidence
        self.last_pose[name] = (gx, gy, k)
        self.hist[name].append(s.d)
        d = float(np.median(self.hist[name]))           # median of the last 3 = no spikes
        mx, my, _ = self.cfg.mount(name)
        ux, uy = UNIT[k]                       # forward
        lx, ly = UNIT[(k + 1) % 4]             # left
        sx, sy = gx + mx * ux + my * lx, gy + mx * uy + my * ly
        dk = {"front": k, "left": (k + 1) % 4, "right": (k - 1) % 4}[name]
        bx, by = UNIT[dk]
        px, py = UNIT[(dk + 1) % 4]
        end = self._cell(sx + (d + 25.0) * bx, sy + (d + 25.0) * by) if d <= self.HIT_MAX else None
        free = set()
        for spread, reach in self.CONE:
            r, stop = 30.0, reach * min(d, self.FREE_MAX) - 50.0
            while r < stop:
                c = self._cell(sx + r * bx + spread * r * px, sy + r * by + spread * r * py)
                if c is not None and c != end:
                    free.add(c)
                r += 25.0
        with self.lock:
            self.rays += 1
            for c in free:
                self.lo[c] = max(-self.LIM, self.lo[c] + self.L_FREE)
                self.free[c] += 1
            if end is not None:
                self.lo[end] = min(self.LIM, self.lo[end] + self.L_HIT)
                self.hits[end] += 1

    def rebuild(self) -> None:
        pass

    # ---- the map ----
    def probability(self) -> np.ndarray:
        """0 = free (white), 0.5 = unknown (grey), 1 = occupied (black)."""
        if self.frozen_prob is not None:
            return self.frozen_prob
        with self.lock:
            lo, seen = self.lo.copy(), (self.hits > 0) | (self.free > 0) | self.visited
        p = 1.0 / (1.0 + np.exp(-lo))
        p[~seen] = 0.5
        return p

    def current(self) -> np.ndarray:
        """Binary map (for the CSV / wall count): occupied with repeated evidence."""
        if self.frozen is not None:
            return self.frozen
        with self.lock:
            lo, h, v = self.lo.copy(), self.hits.copy(), self.visited.copy()
        wall = (lo >= 0.75) & (h >= 2) & ~v
        lone = wall & (_nbr_count(wall) == 0)
        wall &= ~(lone & (h < 5))
        return wall

    def freeze(self) -> np.ndarray:
        if self.frozen is None:
            self.frozen = self.current()
            self.frozen_prob = self.probability()
        return self.frozen

    def display_grid(self) -> np.ndarray:
        p = self.probability()
        r0, c0, size = self.view_window()
        return p[r0:r0 + size, c0:c0 + size]

    def view_window(self) -> tuple[int, int, int]:
        with self.lock:
            used = self.visited | (self.hits >= 2)
        rr, cc = np.nonzero(used)
        n = self.N
        if len(rr) == 0:
            return max(0, n // 2 - 10), max(0, n // 2 - 10), 20
        r0, r1, c0, c1 = rr.min() - 2, rr.max() + 3, cc.min() - 2, cc.max() + 3
        size = int(min(n, max(r1 - r0, c1 - c0, 20)))
        rc, ccn = (r0 + r1) // 2, (c0 + c1) // 2
        r0 = int(clamp(rc - size // 2, 0, n - size))
        c0 = int(clamp(ccn - size // 2, 0, n - size))
        return r0, c0, size

    def final_map(self) -> np.ndarray:
        b = self.freeze()
        r0, c0, size = self.view_window()
        return b[r0:r0 + size, c0:c0 + size]

    def final_occupancy(self) -> np.ndarray:
        self.freeze()
        r0, c0, size = self.view_window()
        return self.frozen_prob[r0:r0 + size, c0:c0 + size]


class RoomController(LapController):
    """Menu 2: map ANY room by following its walls - straight lines and 90 deg
    turns only - then drive home along the robot's own track.

      1. drive straight ahead to the first wall, square up on it (sonar sweep)
      2. right-hand wall following, exactly the competition lap's proven rules
         (face ahead -> stop, turn left; wall ends -> go past, turn right)
      3. back at the first corner after four net left turns = the room's
         boundary is closed -> plan a route home through cells the robot has
         actually driven through (always free) and drive it with 90 deg turns
      4. near the time limit it also goes home that way
    Recovery, the stall supervisor and the anti-loop watchdogs are inherited."""

    def __init__(self, cfg: Config, est: PoseEstimator, sens: SensorBank, mapper: RoomMap,
                 now: float, max_s: float):
        super().__init__(cfg, est, sens, mapper, now)
        self.max_s = max_s
        # rooms have no start X: keep >= general_clearance_mm (10 cm) from every wall
        g = cfg.general_clearance_mm
        self.f_stop = max(self.f_stop, g)
        self.d_ref = self.d_ref_left = max(self.d_ref, g)
        self.clearance = g - 10.0
        self.state = "SCAN"
        self.st = {"turned": 0.0, "last": est.th, "t0": now, "pts": [],
                   "seq": {n: sens.seq for n in SENSORS}}
        self.status = "Looking for the nearest wall (one turn on the spot)"
        self.gx, self.gy = est.x, est.y            # grid pose (cardinal odometry)
        self.ex, self.ey = est.x, est.y
        self.home = (self.gx, self.gy)
        self.ghist: deque = deque(maxlen=40)
        self.P0: Optional[tuple[float, float]] = None
        self.n0 = 0
        self.first_aligned = False
        self.returning = False
        self.legs: list[tuple[float, float]] = []
        self.r_fail = 0
        self.closed = False
        self.seek_limit = 5000.0
        self.counts.update({"laps_closed": 0, "return_legs": 0})
        mapper.pose_at = self._pose_at
        self.truth_pose: Optional[Callable[[], tuple]] = None
        self.P0_truth: Optional[tuple] = None
        mapper.mark_visited(self.gx, self.gy)

    # ---- grid pose: moves only along the axis being driven ----
    def _grid_k(self) -> int:
        return nearest_card(self.est.th)

    def _update_grid(self, now: float) -> None:
        dx, dy = self.est.x - self.ex, self.est.y - self.ey
        self.ex, self.ey = self.est.x, self.est.y
        k = self._grid_k()
        if self.state not in ("PIVOT", "ALIGN", "R_TURN", "SCAN", "FACE0"):
            ux, uy = UNIT[k]
            d = dx * ux + dy * uy                    # signed distance along the axis
            self.gx += d * ux
            self.gy += d * uy
        self.ghist.append((now, self.gx, self.gy, k))
        self.mapper.mark_visited(self.gx, self.gy)

    def map_pose(self) -> tuple[float, float, float]:
        return self.gx, self.gy, self.est.th

    def _pose_at(self, t: float) -> Optional[tuple]:
        best = None
        for e in self.ghist:
            if e[0] <= t + 1e-6:
                best = e
        return (best[1], best[2], best[3]) if best else None

    # ---- arena-only behaviour switched off ----
    def _boundary_ahead(self) -> float:
        return float("inf")

    def _suspect_pose(self) -> None:
        pass

    def _following_outer(self, k: int) -> bool:
        tr = self.track
        return tr.start_path is not None and self.est.path - tr.start_path > 450.0

    def _track_sample(self, s: Sample, d_ref: float, k: int, sgn: int) -> None:
        """Wall-trend heading fixes only (no arena coordinates)."""
        tr = self.track
        if s.d is None or s.d > d_ref + 90.0:
            tr.far += 1
            tr.slope.clear()
            return
        tr.far = 0
        if tr.present == 0 or tr.start_path is None:
            tr.start_path = s.path
        tr.present += 1
        tr.last_present_path = s.path
        if s.d < d_ref - 60.0:
            tr.slope.clear()
            return
        phi = wrap(s.th - CARD[k])
        tr.slope.append((s.path, s.d, phi))
        quick = self.pivots_since_fix > 0
        need_n, need_span = (6, 55.0) if quick else (8, 80.0)
        if len(tr.slope) >= need_n and tr.slope[-1][0] - tr.slope[0][0] >= need_span:
            P = np.array(tr.slope)
            pv, dv = P[:, 0] - P[:, 0].mean(), P[:, 1] - P[:, 1].mean()
            var = float((pv * pv).sum())
            if var > 1e-6:
                m = float((pv * dv).sum()) / var
                resid = dv - m * pv
                if float(np.sqrt((resid * resid).mean())) < 4.0 and abs(m) < 0.5:
                    bias = float(P[:, 2].mean()) - sgn * math.atan(m)
                    pm = float(P[:, 0].mean())
                    if self.pivots_since_fix > 0:
                        self._heading_fix(bias, "wall trend")
                        self.ratio_learn.reset()
                        self.ratio_learn.fix(bias, clamp(bias, -0.40, 0.40), pm)
                    else:
                        applied = clamp(0.5 * bias, -0.06, 0.06)
                        self.est.nudge_heading(-applied)
                        self.ratio_learn.fix(bias, applied, pm)
                    self.counts["heading_fixes"] += 1
            tr.slope = tr.slope[-3:]

    def start_on_wall(self, now: float, r0: Optional[float]) -> bool:
        """Put down with a wall on the RIGHT (like the competition start): follow
        it straight away - the most reliable start.  Returns True if used."""
        if r0 is None or not (25.0 <= r0 <= 260.0):
            return False
        self.set_start_reference(max(r0, self.cfg.general_clearance_mm))   # never hug the wall
        self.first_aligned = True
        self.P0, self.n0, self.n = (self.gx, self.gy), 0, 0
        if self.truth_pose:
            self.P0_truth = self.truth_pose()
        self.state, self.st = "FOLLOW", {}
        self.status = "Following the wall it was put next to"
        self._log(f"wall on the right at {r0:.0f} mm - following it from here")
        return True

    # ---- start: find the nearest wall and face it squarely ----
    def _st_scan(self, now: float) -> tuple:
        """One slow turn on the spot.  The shortest echo of all three sonars is
        the nearest wall, seen square-on; the middle of its flat run is the
        direction to drive.  The turn back is measured with the same encoders,
        so pivot skid cancels out."""
        st = self.st
        # front sonar only: its direction IS the robot's heading, so turning back to it
        # with the same encoders lands exactly (side sonars would add the pivot skid)
        for smp in self.sens.since("front", st["seq"]["front"]):
            st["seq"]["front"] = smp.seq
            if smp.d is not None and smp.d < 2500.0:
                st["pts"].append((st["turned"], smp.d))
        st["turned"] += wrap(self.est.th - st["last"])
        st["last"] = self.est.th
        if st["turned"] < 2 * math.pi + 0.3 and now - st["t0"] < 18.0:
            return 0.0, 0.9
        pts = st["pts"]
        if not pts:
            self._log("no wall within 2.5 m - driving straight ahead")
            return self._start_seek(now)
        # nearest FLAT surface: the shortest range seen at least 3 times in a row of angles
        # (a single stray echo can never be chosen)
        # A flat wall echoes over a wide angle (~40-50 deg); a box corner only over the
        # cone (~30 deg).  Take the nearest WIDE run; if there is none, the widest.
        choice, widest = None, None
        for a0, d0 in sorted(pts, key=lambda p: p[1]):
            near = [a for a, d in pts if abs(d - d0) <= 20.0 and abs(a - a0) < 0.8]
            if len(near) < 3:
                continue
            width = max(near) - min(near)
            if width >= 0.6:
                choice = (near, d0)
                break
            if widest is None or width > widest[2]:
                widest = (near, d0, width)
        if choice is None and widest is not None:
            choice = (widest[0], widest[1])
        if choice is None:
            self._log("no flat wall seen - driving straight ahead")
            return self._start_seek(now)
        near, dmin = choice
        self.seek_limit = dmin + 900.0
        rel = wrap(0.5 * (min(near) + max(near)) - st["turned"])
        self._log(f"nearest wall {dmin:.0f} mm away - turning {math.degrees(rel):+.0f} deg to face it")
        self.state = "FACE0"
        self.st = {"target": wrap(self.est.th + rel), "t0": now, "settle": None}
        return 0.0, 0.0

    def _st_face0(self, now: float) -> tuple:
        cfg, st = self.cfg, self.st
        err = wrap(st["target"] - self.est.th)
        if abs(err) <= math.radians(cfg.pivot_tol_deg) or now - st["t0"] > 7.0:
            st["settle"] = st["settle"] or now
            if now - st["settle"] >= 0.15:
                return self._start_seek(now)
            return 0.0, 0.0
        st["settle"] = None
        return 0.0, math.copysign(clamp(cfg.pivot_gain * abs(err), cfg.pivot_rate_min, 1.5), err)

    def _start_seek(self, now: float) -> tuple:
        # this heading becomes +x of the map; the grid pose stays where it is
        self.est.th = 0.0
        self.n = 0
        self.ex, self.ey = self.est.x, self.est.y
        self.state, self.st = "SEEK", {"start": self.est.path}
        self.progress = (now, self.est.path, self.est.th)
        return 0.0, 0.0

    def _seek_pushing(self) -> bool:
        """Driving at a wall, ranges MUST change.  No front echo and both side
        ranges frozen over 300 mm of wheel travel = caught on something."""
        path = self.est.path
        if path - self.slip_guard_path < 320.0:
            return False
        win = [x for n in SENSORS for x in self.sens.hist[n]
               if x.path >= path - 300.0 and x.seq > self.slip_guard_seq]
        if not win or min(x.path for x in win) > path - 250.0:
            return False
        if any(x.d is not None for x in win if x in self.sens.hist["front"]):
            return False
        for n in ("left", "right"):
            vals = [x.d for x in self.sens.hist[n] if x.path >= path - 300.0 and x.seq > self.slip_guard_seq]
            got = [v for v in vals if v is not None]
            if got and (len(got) < 4 or max(got) - min(got) > 15.0):
                return False
        self.slip_guard_seq, self.slip_guard_path = self.sens.seq, path
        return True

    def _st_seek(self, now: float) -> tuple:
        stop = self._front_check(now)
        if stop:
            return stop
        self.status = "Driving straight to the next wall"
        gone = self.est.path - self.st.get("start", self.est.path)
        if gone > self.seek_limit:
            self.seek_limit = 5000.0
            self.unstick(now, f"{gone:.0f} mm without meeting a wall", min_level=3)
            return 0.0, 0.0
        if self._seek_pushing():
            self.unstick(now, "wheels turning but nothing getting closer", min_level=2)
            return 0.0, 0.0
        return self._speed_for_front(now, self.cfg.cruise_mm_s), self._hold(CARD[self.n % 4])

    def _decide_at_face(self, now: float, f: float) -> tuple:
        if not self.first_aligned:
            # first wall: square up on it so every later move is parallel / perpendicular to the walls
            self.first_aligned = True
            self._log("first wall - squaring up on it (sonar sweep)")
            return self._enter_align(now, 40.0, "DECIDE")
        self.seek_limit = 5000.0                     # only the very first drive has a known length
        if self.P0 is None:
            self.n = nearest_card(self.est.th)
            self.P0, self.n0 = (self.gx, self.gy), self.n + 1
            if self.truth_pose:                      # simulator only: for scoring
                x, y, th = self.truth_pose()
                self.P0_truth = (x, y, th - CARD[self.n % 4])
            self._log(f"first corner at ({self.gx:.0f},{self.gy:.0f}) - following the walls")
        self.fine_count = 0
        if not self.returning and self._right_open_here(now):
            self.counts["convex"] += 1
            self._log(f"wall ahead f={f:.0f} but the RIGHT side is open - turning right")
            return self._enter_pivot(now, -1, "BLIND")
        self.counts["concave"] += 1
        self.convex_chain = 0
        self._log(f"wall ahead f={f:.0f} - turning left")
        return self._enter_pivot(now, +1, "FOLLOW")

    def _enter_pivot(self, now: float, quarter: int, then: str) -> tuple:
        out = super()._enter_pivot(now, quarter, then)
        if self.island:
            # circling a free-standing object: start the boundary loop again on the next wall
            self.P0 = None
        return out

    def _resume_after_backup(self, now: float) -> tuple:
        if self.returning:
            self.state, self.st = "R_PLAN", {}
            return 0.0, 0.0
        return super()._resume_after_backup(now)

    def _return_time(self) -> float:
        d = abs(self.gx - self.home[0]) + abs(self.gy - self.home[1])
        return 2.0 * d / max(60.0, self.cfg.cruise_mm_s) + 20.0

    # ---- main step ----
    def step(self, now: float, t_run: float) -> tuple[float, float]:
        self._update_grid(now)
        if self.done:
            return 0.0, 0.0
        if t_run >= self.max_s:
            self.finish("TIME_LIMIT")
            return 0.0, 0.0
        if not self.returning:
            closed = False
            if self.P0 is not None and self.state == "FOLLOW" and self.n - self.n0 >= 4 and \
                    (self.n - self.n0) % 4 == 0:
                k = self.n % 4
                ux, uy = UNIT[k]
                past = (self.gx - self.P0[0]) * ux + (self.gy - self.P0[1]) * uy     # along the wall
                perp = abs((self.gx - self.P0[0]) * uy) + abs((self.gy - self.P0[1]) * ux)
                if -20.0 <= past <= 600.0 and perp < 600.0:
                    # same wall, same lane distance: the sideways error is the loop's drift - close it
                    if ux:
                        self.gy = self.P0[1]
                    else:
                        self.gx = self.P0[0]
                    self._log(f"loop closed (drift {perp:.0f} mm removed)")
                    closed = True
            if closed or (self.P0 is not None and self.n - self.n0 >= 8):
                self.closed = True
                self.counts["laps_closed"] += 1
                self._log("walls followed all the way round - going home")
                return self._start_return(now)
            if t_run > self.max_s - self._return_time():
                self._log("time nearly up - going home")
                return self._start_return(now)
        if self.state.startswith("R_"):
            return getattr(self, "_st_" + self.state.lower())(now)
        return super().step(now, t_run)

    # ---- going home through cells the robot has driven through ----
    def _start_return(self, now: float) -> tuple:
        self.returning = True
        self.homing = False
        self.state, self.st = "R_PLAN", {}
        return 0.0, 0.0

    def _st_r_plan(self, now: float) -> tuple:
        home = self.mapper._cell(*self.home)
        me = self.mapper._cell(self.gx, self.gy)
        if home is None or me is None:
            self.finish("MAPPED")
            return 0.0, 0.0
        if abs(self.gx - self.home[0]) + abs(self.gy - self.home[1]) < 120.0 or self.r_fail >= 6:
            self.finish("RETURNED_TO_START" if self.r_fail < 6 else "MAPPED")
            return 0.0, 0.0
        with self.mapper.lock:
            vis = self.mapper.visited.copy()
            seen_free = (self.mapper.free >= 2) & (self.mapper.hits == 0)
        wall = self.mapper.current()
        near_wall = wall | (_nbr_count(wall) > 0)
        near_wall = near_wall | (_nbr_count(near_wall) > 0)        # keep 2 cells from walls
        ok = vis | (seen_free & ~near_wall)                          # driven-through or clearly empty
        ok[me] = True
        dist = grid_bfs(ok, me)
        path = bfs_path(dist, home)
        if path is None:
            self._log("no driven route home - stopping here")
            self.finish("MAPPED")
            return 0.0, 0.0
        cs = self.cfg.cell_mm
        pts = [((c + 0.5) * cs, (r + 0.5) * cs) for r, c in path]
        pts[-1] = self.home
        legs = []
        for i in range(1, len(pts) - 1):
            a, b, c = pts[i - 1], pts[i], pts[i + 1]
            if (abs(b[0] - a[0]) > 1.0) != (abs(c[0] - b[0]) > 1.0):
                legs.append(b)
        legs.append(pts[-1])
        self.legs = legs[:12]
        self.status = f"Going home ({len(self.legs)} straight legs)"
        self._log(f"route home: {len(self.legs)} legs")
        return self._r_next(now)

    def _r_next(self, now: float) -> tuple:
        if not self.legs:
            self.state, self.st = "R_PLAN", {}
            return 0.0, 0.0
        x, y = self.legs[0]
        dx, dy = x - self.gx, y - self.gy
        if abs(dx) < 15.0 and abs(dy) < 15.0:
            self.legs.pop(0)
            return self._r_next(now)
        k = (0 if dx > 0 else 2) if abs(dx) >= abs(dy) else (1 if dy > 0 else 3)
        self.state = "R_TURN"
        self.st = {"k": k, "t0": now, "settle": None}
        return 0.0, 0.0

    def _st_r_turn(self, now: float) -> tuple:
        cfg, st = self.cfg, self.st
        err = wrap(CARD[st["k"]] - self.est.th)
        if abs(err) <= math.radians(cfg.pivot_tol_deg):
            st["settle"] = st["settle"] or now
            if now - st["settle"] >= 0.12:
                self.n = st["k"]
                x, y = self.legs[0]
                L = abs(x - self.gx) + abs(y - self.gy)
                self.state = "R_DRIVE"
                self.st = {"k": st["k"], "deadline": now + L / 50.0 + 6.0}
                self.counts["return_legs"] += 1
            return 0.0, 0.0
        st["settle"] = None
        if now - st["t0"] > 7.0:
            self.r_fail += 1
            self.state, self.st = "R_PLAN", {}
            return 0.0, 0.0
        return 0.0, math.copysign(clamp(cfg.pivot_gain * abs(err), cfg.pivot_rate_min, cfg.pivot_rate_max), err)

    def _st_r_drive(self, now: float) -> tuple:
        cfg, k = self.cfg, self.st["k"]
        x, y = self.legs[0]
        ux, uy = UNIT[k]
        togo = (x - self.gx) * ux + (y - self.gy) * uy
        if togo <= 10.0:
            self.legs.pop(0)
            return self._r_next(now)
        if now > self.st["deadline"]:
            self.r_fail += 1
            self.state, self.st = "R_PLAN", {}
            return 0.0, 0.0
        f = self.sens.front.value(now, self.est.path, self.est.th, 1.2)
        if f is not None and f < self.f_stop + 5.0 and togo > f + 60.0:
            # a wall where the route says there is none: the pose has drifted along this axis.
            # The wall is real - take the position from it and re-plan.
            self.r_fail += 1
            self._log(f"wall {f:.0f} mm ahead on the way home - re-planning around it")
            sx, sy = self.gx + (self.cfg.front_sensor_x_mm + f + 25.0) * ux, \
                self.gy + (self.cfg.front_sensor_x_mm + f + 25.0) * uy
            c = self.mapper._cell(sx, sy)
            if c is not None:
                with self.mapper.lock:                 # remember it: the next route goes round
                    self.mapper.hits[c] += 10
                    self.mapper.visited[c] = False
            self.state, self.st = "R_PLAN", {}
            return 0.0, 0.0
        v = min(cfg.cruise_mm_s, cfg.approach_min_mm_s + 1.2 * togo)
        v = self._speed_for_front(now, v)
        return v, self._hold(CARD[k])


# =============================================================================
# 8. RUNTIME LOOP (shared by hardware and simulator)
# =============================================================================

class Telemetry:
    """Thread-safe JSON snapshot for the read-only browser dashboard."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.lock = threading.Lock()
        self.json = json.dumps({"mode": mode, "status": "starting"})
        self.trail: list[list[float]] = []

    def update(self, ctl, est: PoseEstimator, mapper, sens: SensorBank, now: float, t_run: float) -> None:
        px, py, pth = ctl.map_pose() if hasattr(ctl, "map_pose") else (est.x, est.y, est.th)
        if not self.trail or math.hypot(px - self.trail[-1][0], py - self.trail[-1][1]) > 20:
            self.trail.append([round(px, 1), round(py, 1)])
            if len(self.trail) > 3000:
                self.trail = self.trail[-2500:]
        sensors = {}
        for n in SENSORS:
            s = sens.last(n)
            age = None if s is None else now - s.t
            sensors[n] = {"valid": bool(s is not None and s.d is not None and age < 1.0),
                          "distance_mm": None if s is None or s.d is None else round(s.d, 1),
                          "age_s": None if age is None else round(age, 2)}
        counts = getattr(ctl, "counts", {})
        grid = mapper.display_grid()
        if hasattr(mapper, "view_window"):
            r0, c0, size = mapper.view_window()
            cs = mapper.cfg.cell_mm
            origin, extent = [c0 * cs, r0 * cs], size * cs
        else:
            origin, extent = [0.0, 0.0], mapper.cfg.arena_mm
        state = {
            "mode": self.mode, "status": ctl.status if ctl else "waiting",
            "motion_phase": ctl.state if ctl else "WAIT",
            "elapsed_s": round(t_run, 1),
            "pose": {"x_mm": px, "y_mm": py, "heading_rad": pth},
            "trail": self.trail, "sensors": sensors,
            "grid": np.round(grid, 2).tolist(),
            "origin_mm": origin, "extent_mm": extent,
            "plan": getattr(ctl, "plan_pts", []) if ctl else [],
            "wall_cells": int(mapper.current().sum()),
            "turns": int(getattr(ctl, "n", 0)) if ctl else 0,
            "counts": counts,
            "odometry_scale": round(est.scale, 4),
        }
        text = json.dumps(state, separators=(",", ":"), allow_nan=False, default=float)
        with self.lock:
            self.json = text

    def get(self) -> str:
        with self.lock:
            return self.json


class CommandShaper:
    """(v, w) from a controller -> wheel speeds that are smooth AND executable.
      * acceleration / deceleration limits (no jerks, less wheel slip)
      * a zero command still stops at once (precise stops at faces)
      * no wheel is ever asked for a speed between 0 and min_wheel_mm_s:
        a tiny command is scaled up (same curvature), a tiny inner wheel
        becomes 0 or the minimum.  So every command really moves the robot."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.v = 0.0
        self.w = 0.0

    def reset(self) -> None:
        self.v = self.w = 0.0

    def shape(self, v: float, w: float, dt: float, half: float) -> tuple[float, float]:
        cfg = self.cfg
        if abs(v) < 1e-6 and abs(w) < 1e-6:
            self.v = self.w = 0.0
            return 0.0, 0.0
        up = abs(v) > abs(self.v) and v * self.v >= 0.0
        lim = (cfg.accel_mm_s2 if up else cfg.decel_mm_s2) * dt
        self.v += clamp(v - self.v, -lim, lim)
        lim_w = cfg.ang_accel_rad_s2 * dt
        self.w += clamp(w - self.w, -lim_w, lim_w)
        vl, vr = self.v - self.w * half, self.v + self.w * half
        m = cfg.min_wheel_mm_s
        big = max(abs(vl), abs(vr))
        if big < 1e-6:                       # ramp still at 0: start at the minimum
            vl, vr = v - w * half, v + w * half
            big = max(abs(vl), abs(vr))
        if big < m:
            k = m / big
            vl, vr = vl * k, vr * k
        out = []
        for t in (vl, vr):
            if 0.0 < abs(t) < m:
                t = 0.0 if abs(t) < 0.5 * m else math.copysign(m, t)
            out.append(t)
        return out[0], out[1]


class Supervisor:
    """Last line of defence against a robot that just sits there:
      * no motor command for idle_limit_s (and the run is not over), or
      * a command but the wheels not turning for stall_limit_s
    -> the controller is told to recover (its recovery escalates if the
    previous one did not help).  It never ends the run by itself."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.idle_since: Optional[float] = None
        self.stall_since: Optional[float] = None
        self.events = 0

    def check(self, now: float, vl: float, vr: float, io) -> Optional[str]:
        cfg = self.cfg
        if vl == 0.0 and vr == 0.0:
            self.stall_since = None
            if self.idle_since is None:
                self.idle_since = now
            elif now - self.idle_since > cfg.idle_limit_s:
                self.idle_since = None
                self.events += 1
                return "no motor command"
            return None
        self.idle_since = None
        if io.wheel_speed() > 10.0:
            self.stall_since = None
            return None
        if self.stall_since is None:
            self.stall_since = now
        elif now - self.stall_since > cfg.stall_limit_s:
            self.stall_since = None
            self.events += 1
            return "wheels not turning"
        return None


class SafetyEnvelope:
    """Minimum distance to obstacles, enforced on EVERY motor command whatever
    the navigation is doing:
      * front: speed shrinks as the gap closes; below min_clearance_mm no
        forward motion at all; inside the HC-SR04 dead zone (< 45 mm) it backs off
      * sides: closer than side_clearance_mm -> slow and steer away
    The front gap comes from the FrontTracker (memory: a missed echo is not
    'nothing there')."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.events = 0

    def apply(self, v: float, w: float, now: float, sens: SensorBank, est: PoseEstimator,
              clearance: float) -> tuple[float, float]:
        cfg = self.cfg
        if v > 0.0:
            f = sens.front.value(now, est.path, est.th)
            if f is not None:
                if f < 45.0:
                    self.events += 1
                    return -cfg.creep_mm_s, 0.0              # too close for the sonar: back off
                if f < clearance:
                    self.events += 1
                    v = 0.0
                else:
                    v = min(v, cfg.approach_min_mm_s + 0.6 * (f - clearance))
        if v > 0.0:
            for name, away in (("left", -1.0), ("right", 1.0)):
                d = sens.robust(name, now, 0.45)
                if d is not None and d < cfg.side_clearance_mm:
                    self.events += 1
                    v = min(v, cfg.approach_min_mm_s)
                    w = clamp(w + away * 0.02 * (cfg.side_clearance_mm - d), -cfg.omega_max, cfg.omega_max)
        return v, w


def effective_config(io, cfg: Config) -> Config:
    """Cruise speed capped at 80 % of what the motors can reach at max_pwm."""
    try:
        top = float(io.top_speed())
    except Exception:
        return cfg
    cruise = clamp(min(cfg.cruise_mm_s, 0.8 * top), 2.0 * cfg.min_wheel_mm_s, 400.0)
    return dc_replace(cfg, cruise_mm_s=cruise)


def run_controller(io, cfg: Config, est: PoseEstimator, sens: SensorBank, mapper, ctl,
                   tele: Optional[Telemetry] = None, button_stop: bool = True,
                   rebuild_every: Optional[float] = None, quiet: bool = False) -> float:
    """Fixed-rate control loop: odometry -> one sonar ping -> mapping ->
    controller -> wheel speeds.  Any fault stops the motors and keeps the map."""
    sched = PingScheduler()
    shaper = CommandShaper(cfg)
    sup = Supervisor(cfg)
    env = SafetyEnvelope(cfg)
    t0 = io.now()
    nxt = t0
    t_last = t0
    last_ping = -1.0
    tags: dict = {}
    order: deque = deque()
    last_rebuild, last_tele, last_print = t0, 0.0, t0
    btn_since = None
    now = t0
    try:
        while not ctl.done:
            now = io.now()
            dl, dr = io.read_wheels()
            est.predict(dl, dr)
            if not getattr(ctl, "pose_suspect", False):
                mapper.add_pose(est.x, est.y, est.path)
            fire = None
            if now - last_ping >= cfg.ping_interval_s - 0.004:     # HC-SR04 spacing
                fire = sched.next(ctl.sensor_weights(now))
                last_ping = now
            tags[now] = (est.snapshot(), ctl.is_straight(), ctl.seg)
            order.append(now)
            while len(order) > 12:
                tags.pop(order.popleft(), None)
            for rd in io.sonar_cycle(fire, now):
                tag = tags.get(rd.t) or tags[order[-1]]
                s = sens.add(rd.name, rd.d, rd.t, tag[0])
                mapper.add_reading(rd.name, s, tag[2], tag[1])
            v, w = ctl.step(now, now - t0)
            if ctl.done:
                break
            v, w = env.apply(v, w, now, sens, est, getattr(ctl, "clearance", cfg.min_clearance_mm))
            vl, vr = shaper.shape(v, w, max(1e-3, now - t_last), 0.5 * est.track)
            t_last = now
            io.command(vl, vr)
            why = sup.check(now, vl, vr, io)
            if why is None and getattr(io, "take_bump", None) and io.take_bump() and \
                    getattr(ctl, "state", "") not in ("BACKUP", "STOP"):
                why = "bumped into something"
                sup.events += 1
            if why is not None:
                ctl.unstick(now, why)
                shaper.reset()
            if button_stop and now - t0 > 3.0:
                if io.button_pressed():
                    btn_since = btn_since or now
                    if now - btn_since >= 0.08:
                        ctl.finish("STOPPED_BY_BUTTON")
                else:
                    btn_since = None
            if rebuild_every and now - last_rebuild >= rebuild_every and \
                    getattr(ctl, "state", "") in ("STOP", "PIVOT", "ALIGN"):
                mapper.rebuild()                 # only while the wheels are not driving straight
                last_rebuild = io.now()
            if tele is not None and now - last_tele >= 0.25:
                tele.update(ctl, est, mapper, sens, now, now - t0)
                last_tele = now
            if not quiet and now - last_print >= 5.0:
                last_print = now
                print(f"  t={now - t0:5.1f}s  {ctl.state:7s} n={getattr(ctl, 'n', 0):+d}  "
                      f"pose=({est.x:5.0f},{est.y:5.0f},{math.degrees(est.th):6.1f})  {ctl.status}")
            nxt += cfg.tick_s
            if nxt < io.now() - 0.2:
                nxt = io.now()
            io.sleep_until(nxt)
    except KeyboardInterrupt:
        ctl.finish("INTERRUPTED")
    except Exception as exc:  # stop safely, keep the map
        import traceback
        traceback.print_exc()
        ctl.finish(f"FAULT {type(exc).__name__}: {exc}")
    finally:
        io.brake()
    if tele is not None:
        tele.update(ctl, est, mapper, sens, io.now(), now - t0)
    return now - t0


def wait_for_start(io, cfg: Config, sens: SensorBank, est: PoseEstimator, use_button: bool,
                   status_cb: Optional[Callable[[dict], None]] = None,
                   warmup_s: float = 1.2) -> dict:
    """Sample the sonars while waiting.  With the button: start on RELEASE of
    a press (so the hand is off the robot when it moves)."""
    sched = PingScheduler()
    weights = {"right": 2.0, "front": 1.0, "left": 1.0}
    t_enter = io.now()
    pressed_at = None
    armed = not (use_button and io.button_pressed())
    last_status = 0.0
    io.brake()
    while True:
        now = io.now()
        io.read_wheels()
        for rd in io.sonar_cycle(sched.next(weights), now):
            sens.add(rd.name, rd.d, rd.t, est.snapshot())
        if use_button:
            p = io.button_pressed()
            if not armed:
                armed = not p
            elif p and pressed_at is None:
                pressed_at = now
            elif not p and pressed_at is not None:
                if now - pressed_at >= 0.04 and now - t_enter >= 0.8:
                    break
                pressed_at = None
        elif now - t_enter >= warmup_s:
            break
        if status_cb and now - last_status >= 1.0:
            last_status = now
            vals = {n: (sens.last(n).d if sens.last(n) else None) for n in SENSORS}
            status_cb(vals)
        io.sleep_until(now + cfg.tick_s)
    out = {}
    for name in SENSORS:
        vals = [s.d for s in list(sens.hist[name])[-9:] if s.d is not None]
        out[name] = float(np.median(vals)) if len(vals) >= 3 else None
    return out


class MirrorIO:
    """Runs the whole program as its own mirror image.  Used when the robot is
    put down with the start wall on its LEFT: left/right wheels and left/right
    side sonars are exchanged at the io boundary, so the software keeps doing
    exactly what it was tested for (wall on its 'right', right-hand rule) and
    the real robot does the mirror image (wall on its left, left-hand rule,
    turns in the opposite direction).  The finished map is flipped back."""
    _SW = {"left": "right", "right": "left"}

    def __init__(self, io):
        self._io = io
        self.mirrored = True

    def __getattr__(self, name):
        return getattr(self._io, name)

    def command(self, vl: float, vr: float) -> None:
        self._io.command(vr, vl)

    def read_wheels(self) -> tuple[float, float]:
        dl, dr = self._io.read_wheels()
        return dr, dl

    def sonar_cycle(self, fire: Optional[str], now: Optional[float] = None) -> list:
        out = self._io.sonar_cycle(self._SW.get(fire, fire), now)
        return [Reading(self._SW.get(r.name, r.name), r.d, r.t) for r in out]


def _start_pivot(io, cfg: Config, th: float, target: float, timeout_s: float = 7.0) -> float:
    """Pivot on the spot until the encoder heading reaches target (rad).
    Returns the updated encoder heading."""
    track = cfg.track_eff
    io.read_wheels()
    t0 = io.now()
    while True:
        now = io.now()
        dl, dr = io.read_wheels()
        th += (dr - dl) / track
        err = target - th
        if abs(err) < math.radians(2.0) or now - t0 > timeout_s:
            break
        w = clamp(cfg.pivot_gain * err, -cfg.pivot_rate_max, cfg.pivot_rate_max)
        if abs(w) < cfg.pivot_rate_min:
            w = math.copysign(cfg.pivot_rate_min, w)
        v = w * track / 2.0
        io.command(-v, v)
        io.sleep_until(now + cfg.tick_s)
    io.brake()
    t1 = io.now() + 0.35
    while io.now() < t1:                         # let it settle, count the coast
        now = io.now()
        dl, dr = io.read_wheels()
        th += (dr - dl) / track
        io.brake()
        io.sleep_until(now + cfg.tick_s)
    if hasattr(io, "take_bump"):
        io.take_bump()
    return th


def _front_median(io, cfg: Config, secs: float = 0.7) -> Optional[float]:
    vals = []
    io.sonar_cycle(None, io.now())
    t_end = io.now() + secs
    while True:
        now = io.now()
        fire = "front" if now < t_end else None
        for rd in io.sonar_cycle(fire, now):
            if rd.name == "front" and rd.d is not None:
                vals.append(rd.d)
        if fire is None:
            break
        io.sleep_until(now + max(cfg.ping_interval_s, 0.07))
    return float(np.median(vals)) if len(vals) >= 3 else None


def check_start_wiring(io, cfg: Config, sens: SensorBank, med: dict):
    """Find out where the start wall REALLY is.

    The side reading alone cannot tell 'wall on the left' from 'sensors
    crossed', and guessing wrong mirrors every steering correction (the robot
    then steers INTO the wall, bumps and loops).  So, when one side clearly
    has the wall and the other is open, the robot pivots 90 deg LEFT, reads
    the FRONT sonar (which needs no left/right wiring) and pivots back:
      front sees the wall  -> the wall is physically on the LEFT
      front sees far/open  -> the wall is physically on the RIGHT
    Then: the side sensor that saw the wall becomes the software 'right'
    sensor, and if the wall is on the left the whole run is mirrored
    (left-hand rule).  Returns (io, r0, note, mirrored)."""
    def near(v):
        return v is not None and 30.0 <= v <= 260.0
    r, l = med.get("right"), med.get("left")
    rs = "no echo" if r is None else f"{r:.0f}"
    ls = "no echo" if l is None else f"{l:.0f}"
    if not near(r) and not near(l):
        return io, r, (f"WARNING: no wall beside the robot at the start (right {rs}, left {ls} mm) - "
                       f"put it on the X with a wall beside it"), False
    if near(r) and near(l) and abs(r - l) < 45.0:
        # a corridor (an obstacle right beside the start spot): a look cannot tell
        # which side is the outer wall - keep the normal right-hand run
        return io, r, f"start: corridor (right {rs}, left {ls} mm) - normal right-hand run", False
    # the closer side is the start wall (the X is 150 mm from it); the other side
    # may also echo (an obstacle, a corner) - the front look below decides
    if near(r) and (not near(l) or r <= l):
        # the usual placement: wall on the right, plugs as labelled - start at once
        return io, r, f"start: wall on the RIGHT (right {rs}, left {ls} mm) - normal run", False
    near_name, near_d, far_d = "left", l, r
    if os.environ.get("TERRA_NOLOOK"):          # test hook: trust the plug labels
        io = MirrorIO(io)
        sens.swap_sides()
        return io, near_d, f"start: wall on the LEFT (right {rs}, left {ls} mm) - MIRRORED run (no look)", True
    wall_phys, F = near_name, None
    try:
        th = _start_pivot(io, cfg, 0.0, math.pi / 2)
        F = _front_median(io, cfg)
        _start_pivot(io, cfg, th, 0.0)
        far_eff = 2500.0 if far_d is None else far_d
        if F is not None and abs(F - near_d) < abs(F - far_eff) and F < near_d + 120.0:
            wall_phys = "left"
        elif F is None or abs(F - far_eff) <= abs(F - near_d):
            wall_phys = "right"
    except Exception as exc:                                  # never block the start
        F = None
        wall_phys = near_name
        print(f"start look failed ({exc}) - using side readings")
    crossed = near_name != wall_phys
    mirrored = wall_phys == "left"
    if crossed and hasattr(io, "swap_side_sonars"):
        io.swap_side_sonars()
        sens.swap_sides()
    if mirrored:
        io = MirrorIO(io)
        sens.swap_sides()
    fs = "no echo" if F is None else f"{F:.0f}"
    note = (f"start look: right {rs}, left {ls}, front-after-left-turn {fs} mm -> wall physically on the "
            f"{wall_phys.upper()}"
            + (" | side sensor plugs CROSSED - swapped in software" if crossed else " | sensor plugs OK")
            + (" | MIRRORED run (left-hand wall following, map flipped back)" if mirrored else ""))
    return io, near_d, note, mirrored


def run_competition(io, cfg: Config, use_button: bool = True, dashboard: bool = False,
                    label: str = "competition", status_cb=None, quiet: bool = False) -> dict:
    cfg = effective_config(io, cfg)
    sx, sy = cfg.lane_mm, cfg.lane_mm
    est = PoseEstimator(cfg, sx, sy, 0.0)
    sens = SensorBank()
    mapper = ArenaMapper(cfg)
    tele = Telemetry("COMPETITION" if label == "competition" else "PRACTICE LAP")
    server = start_dashboard(cfg, tele) if dashboard else None
    if not quiet:
        print("\nREADY.  Robot centre on the X, facing along a wall (wall on its left OR right - it checks).")
        print("Press and release the start button." if use_button else "Starting...")
    med = wait_for_start(io, cfg, sens, est, use_button, status_cb)
    enc_note = io.verify_encoders() if hasattr(io, "verify_encoders") else ""
    if enc_note and not quiet:
        print(enc_note)
    io, r0, wiring_note, mirrored = check_start_wiring(io, cfg, sens, med)
    if mirrored:
        est.ratio = 1.0 / est.ratio       # right/left wheel-size ratio seen through the mirror
    if wiring_note and not quiet:
        print("\n" + wiring_note)
    ctl = LapController(cfg, est, sens, mapper, io.now())
    if getattr(io, "is_sim", False):
        ctl.truth_fn = lambda: f"{io.x:5.0f},{io.y:5.0f},{math.degrees(io.th):6.1f}"
    ctl.track.reset(ctl._last_seq("right"))
    ctl.set_start_reference(r0)
    if wiring_note:
        ctl._log(wiring_note)
    if enc_note:
        ctl._log(enc_note)
    if not quiet:
        print(f"START  (right reference {r0 if r0 is None else round(r0)} mm, cruise {cfg.cruise_mm_s:.0f} mm/s)")
    t_run = run_controller(io, cfg, est, sens, mapper, ctl, tele, button_stop=use_button,
                           rebuild_every=3.0 if dashboard else None, quiet=quiet)
    binary = mapper.freeze()                      # THE official map - never rebuilt after this
    if mirrored:
        binary = np.ascontiguousarray(binary[::-1])   # mirror image -> real arena (start wall on top)
    report = {
        "version": VERSION, "label": label, "result": ctl.result, "run_time_s": round(t_run, 2),
        "pose_end": [round(est.x, 1), round(est.y, 1), round(math.degrees(est.th), 1)],
        "wall_cells": int(binary.sum()), "inner_square": mapper.inner, "inner_source": mapper.inner_source,
        "obstacles": [[list(c) for c in cells] for cells in mapper.obstacles],
        "faces": {k: v[0] for k, v in mapper.faces.items()},
        "counts": ctl.counts, "net_turns": ctl.n, "odometry_scale": round(est.scale, 4),
        "track_mult": round(est.track_mult, 4),
        "wheel_ratio": round(1.0 / est.ratio if mirrored else est.ratio, 5), "mirrored": mirrored,
        "lane_reference_mm": round(ctl.d_ref, 1), "wiring_note": wiring_note, "log": ctl.log[-1500:],
    }
    if not getattr(io, "is_sim", False):
        save_map_files(binary, report, prefix=label)
    if tele is not None:
        tele.update(ctl, est, mapper, sens, io.now(), t_run)
    report["binary"] = binary
    report["server"] = server
    if not quiet:
        print_summary(report)
    return report


def print_summary(rep: dict) -> None:
    print("\nRUN SUMMARY")
    print(f"  result        : {rep['result']}")
    print(f"  run time      : {rep['run_time_s']:.1f} s")
    print(f"  end pose (est): {rep['pose_end']}")
    print(f"  wall cells    : {rep['wall_cells']}  inner square {rep['inner_square']} ({rep['inner_source']})")
    print(f"  obstacles     : {len(rep['obstacles'])}")
    print(f"  events        : {rep['counts']}")


# =============================================================================
# 9. MAP OUTPUT: files, HDMI screen (framebuffer or window), web dashboard
# =============================================================================

def render_map_rgb(binary: np.ndarray, width: int = 1200, height: int = 1200) -> np.ndarray:
    """Arena Spec §6.4 display: seen from above, start spot bottom-left, 30x30
    cells with visible lines, wall cells filled black, >= 80 % of the height,
    nothing else drawn."""
    n = binary.shape[0]
    cell = max(4, int(min(width, height) * 0.92) // n)
    side = cell * n
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    ox, oy = (width - side) // 2, (height - side) // 2
    grey = np.issubdtype(binary.dtype, np.floating)     # occupancy probabilities: grey scale
    for r in range(n):
        y0 = oy + (n - 1 - r) * cell
        for c in range(n):
            if grey:
                img[y0:y0 + cell, ox + c * cell:ox + (c + 1) * cell] = int(round(255 * (1.0 - binary[r, c])))
            elif binary[r, c]:
                img[y0:y0 + cell, ox + c * cell:ox + (c + 1) * cell] = 0
    lw = max(1, cell // 22)
    for i in range(n + 1):
        p = i * cell
        img[oy + p - lw // 2: oy + p - lw // 2 + lw, ox:ox + side] = 140
        img[oy:oy + side, ox + p - lw // 2: ox + p - lw // 2 + lw] = 140
    bw = max(2, cell // 8)
    img[oy - bw:oy, ox - bw:ox + side + bw] = 30
    img[oy + side:oy + side + bw, ox - bw:ox + side + bw] = 30
    img[oy - bw:oy + side + bw, ox - bw:ox] = 30
    img[oy - bw:oy + side + bw, ox + side:ox + side + bw] = 30
    return img


def write_png(path: Path, rgb: np.ndarray) -> None:
    import struct
    import zlib
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    path.write_bytes(png)


def save_map_files(binary: np.ndarray, report: dict, prefix: str = "competition") -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    rgb = render_map_rgb(binary, 1200, 1200)
    for name in (f"{prefix}_map", f"{prefix}_map_{stamp}"):
        write_png(OUT_DIR / f"{name}.png", rgb)
        with (OUT_DIR / f"{name}.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            for row in binary[::-1]:                     # top row first, as displayed
                w.writerow(["wall" if v else "no wall" for v in row])
    rep = {k: v for k, v in report.items()
           if k not in ("binary", "server", "occupancy", "mapper", "est", "ctl")}
    # plain-text run log (what the robot decided and why) - send this when something goes wrong
    lines = [f"{prefix} run {stamp}  result={report.get('result')}  time={report.get('run_time_s')} s",
             f"counts={report.get('counts')}", ""] + list(report.get("log", []))
    (OUT_DIR / f"{prefix}_log.txt").write_text("\n".join(str(x) for x in lines) + "\n")
    (OUT_DIR / f"{prefix}_report_{stamp}.json").write_text(json.dumps(rep, indent=2, default=str))
    (OUT_DIR / f"{prefix}_report.json").write_text(json.dumps(rep, indent=2, default=str))
    print(f"Map frozen and saved: {OUT_DIR / (prefix + '_map.png')}  (+ .csv)")
    return OUT_DIR / f"{prefix}_map.png"


def load_map_csv(path: Path) -> np.ndarray:
    rows = [r for r in csv.reader(path.open()) if r]
    b = np.array([[1 if v.strip() == "wall" else 0 for v in r] for r in rows], dtype=np.uint8)
    return b[::-1].copy()


class Framebuffer:
    """Draws straight onto the HDMI console framebuffer (no desktop needed)."""

    def __init__(self, dev: str = "/dev/fb0"):
        base = Path("/sys/class/graphics") / Path(dev).name
        self.dev = dev
        self.w, self.h = (int(v) for v in (base / "virtual_size").read_text().strip().split(","))
        self.bpp = int((base / "bits_per_pixel").read_text().strip())
        stride_file = base / "stride"
        self.stride = int(stride_file.read_text().strip()) if stride_file.exists() else self.w * self.bpp // 8
        if self.bpp not in (16, 24, 32):
            raise RuntimeError(f"unsupported framebuffer depth {self.bpp}")

    def show(self, rgb: np.ndarray) -> None:
        r, g, b = (rgb[..., i].astype(np.uint32) for i in range(3))
        if self.bpp == 16:
            px = (((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)).astype("<u2")
            data = px.view(np.uint8).reshape(self.h, self.w * 2)
        elif self.bpp == 24:
            data = np.stack([b, g, r], axis=-1).astype(np.uint8).reshape(self.h, self.w * 3)
        else:
            data = np.stack([b, g, r, np.full_like(r, 255)], axis=-1).astype(np.uint8).reshape(self.h, self.w * 4)
        if data.shape[1] < self.stride:
            pad = np.zeros((self.h, self.stride - data.shape[1]), dtype=np.uint8)
            data = np.concatenate([data, pad], axis=1)
        with open(self.dev, "r+b") as fh:
            fh.write(data.tobytes())


def _console_quiet() -> None:
    for tty in ("/dev/tty1", "/dev/tty0"):
        try:
            with open(tty, "w") as fh:
                fh.write("\033[?25l\033[2J\033[H")
            break
        except Exception:
            continue


def show_map_on_screen(binary: np.ndarray, hold: Optional[Callable[[], bool]] = None,
                       window_ok: bool = True, png_name: str = "competition_map.png") -> str:
    """Show the frozen map on HDMI.  Uses a desktop window if one is available,
    otherwise the console framebuffer (redrawn every 2 s so a monitor that is
    plugged in afterwards shows it immediately).  `hold()` returns False to stop."""
    if window_ok and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        try:
            import matplotlib.pyplot as plt
            rgb = render_map_rgb(binary, 1080, 1080)
            fig = plt.figure("Terra Incognita - grid map", figsize=(9, 9), facecolor="white")
            ax = fig.add_axes([0, 0, 1, 1])
            ax.imshow(rgb, interpolation="nearest")
            ax.axis("off")
            try:
                fig.canvas.manager.full_screen_toggle()
            except Exception:
                pass
            plt.show(block=True)
            return "window"
        except Exception as exc:
            print(f"(window display unavailable: {exc})")
    try:
        fb = Framebuffer()
    except Exception as exc:
        print(f"(no HDMI framebuffer: {exc}) - open {OUT_DIR / png_name} instead "
              f"(or see README 4: HDMI display setup)")
        return "none"
    _console_quiet()
    rgb = render_map_rgb(binary, fb.w, fb.h)
    print(f"Map on HDMI framebuffer {fb.w}x{fb.h}." + ("" if hold is None else
          "  (Ctrl+C returns; in boot mode hold the button 3 s for a new run)"))
    while True:
        try:
            fb.show(rgb)
        except Exception as exc:
            print(f"(framebuffer write failed: {exc})")
            return "none"
        if hold is None:
            return "framebuffer"
        t_end = time.monotonic() + 2.0
        while time.monotonic() < t_end:
            if not hold():
                return "framebuffer"
            time.sleep(0.05)


_DASHBOARD_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Terra Incognita - live robot map</title>
<style>
:root{color-scheme:dark;--bg:#0b1220;--panel:#121d2e;--panel2:#18263a;--line:#2a3b52;--text:#e8eef7;--muted:#9aabc1;--green:#55d6a3;--amber:#f5c66b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{display:flex;align-items:center;justify-content:space-between;gap:16px;padding:16px 22px;border-bottom:1px solid var(--line);background:#0e1828;position:sticky;top:0}
h1{font-size:19px;margin:0;font-weight:700;letter-spacing:.02em}.sub{font-size:12px;color:var(--muted);margin-top:3px}
.pill{border:1px solid var(--line);border-radius:999px;padding:6px 11px;color:var(--amber);font-size:12px}.pill.live{color:var(--green);border-color:#28634f}
main{max-width:1450px;margin:0 auto;padding:18px;display:grid;grid-template-columns:minmax(300px,1.25fr) minmax(280px,.85fr);gap:18px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px;min-width:0}.panel h2{font-size:14px;margin:0 0 12px;letter-spacing:.04em;text-transform:uppercase}
.map-wrap{width:100%;max-width:900px;margin:auto;aspect-ratio:1;background:#777;border:1px solid #526176;border-radius:8px;overflow:hidden}canvas{display:block;width:100%;height:100%}
.legend{display:flex;flex-wrap:wrap;gap:15px;margin-top:12px;color:var(--muted);font-size:12px}.sw{display:inline-block;width:12px;height:12px;vertical-align:-2px;margin-right:5px;border:1px solid #64748b}
.cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.metric{background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:11px}.metric .k{font-size:11px;color:var(--muted);text-transform:uppercase}.metric .v{font-size:19px;font-weight:650;margin-top:3px;overflow-wrap:anywhere}
.section{margin-top:18px}.sg{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}.sensor{background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:10px}.sensor .n{font-size:11px;color:var(--muted);text-transform:uppercase}.sensor .d{font-size:16px;font-weight:650}
.details{display:grid;grid-template-columns:1fr auto;gap:8px 14px;font-size:13px}.details .k{color:var(--muted)}.details .v{text-align:right;overflow-wrap:anywhere}
@media(max-width:850px){main{grid-template-columns:1fr}}
</style></head><body>
<header><div><h1>TERRA INCOGNITA</h1><div class="sub">Telemetry sent by the robot - display only, no control</div></div><div id="conn" class="pill">CONNECTING</div></header>
<main><section class="panel"><h2>Live occupancy map</h2>
<div class="map-wrap"><canvas id="map" width="900" height="900"></canvas></div>
<div class="legend"><span><i class="sw" style="background:#000"></i>Occupied</span><span><i class="sw" style="background:#808080"></i>Unknown</span><span><i class="sw" style="background:#fff"></i>Seen free</span><span><i class="sw" style="background:#238be8"></i>Trail</span><span><i class="sw" style="background:#e53935"></i>Robot</span></div>
<div class="sub" style="margin-top:10px" id="ext">3000 x 3000 mm, 100 mm cells, start spot bottom-left</div></section>
<section class="panel"><h2>Robot</h2><div class="cards">
<div class="metric"><div class="k">Mode</div><div class="v" id="mode">-</div><div class="sub" id="phase">-</div></div>
<div class="metric"><div class="k">Elapsed</div><div class="v" id="el">-</div><div class="sub">s</div></div>
<div class="metric"><div class="k">X / Y</div><div class="v" id="xy">-</div><div class="sub">mm</div></div>
<div class="metric"><div class="k">Heading</div><div class="v" id="hd">-</div><div class="sub">net quarter turns <span id="turns">-</span></div></div></div>
<div class="section"><h2>Ultrasonic</h2><div class="sg">
<div class="sensor"><div class="n">Front</div><div class="d" id="front">-</div></div>
<div class="sensor"><div class="n">Left</div><div class="d" id="left">-</div></div>
<div class="sensor"><div class="n">Right</div><div class="d" id="right">-</div></div></div></div>
<div class="section"><h2>SLAM</h2><div class="details">
<span class="k">Status</span><span class="v" id="status">-</span>
<span class="k">Wall cells</span><span class="v" id="walls">-</span>
<span class="k">Events</span><span class="v" id="counts">-</span>
<span class="k">Odometry scale</span><span class="v" id="scale">-</span>
<span class="k">Updated</span><span class="v" id="upd">-</span></div></div></section></main>
<script>
const cv=document.getElementById('map'),cx=cv.getContext('2d'),el=i=>document.getElementById(i),put=(i,v)=>el(i).textContent=v;
let S={};function pt(p){const E=S.extent_mm||3000,o=S.origin_mm||[0,0];return[(p[0]-o[0])/E*cv.width,cv.height-(p[1]-o[1])/E*cv.height]}
function draw(s){S=s;const g=s.grid,n=g.length,w=cv.width/n;
for(let r=0;r<n;r++)for(let c=0;c<n;c++){const p=g[r][c];const v=Math.round(255*(1-Math.min(1,Math.max(0,p))));cx.fillStyle=`rgb(${v},${v},${v})`;cx.fillRect(c*w,(n-1-r)*w,Math.ceil(w),Math.ceil(w));}
cx.strokeStyle='rgba(70,90,110,.5)';cx.lineWidth=1;for(let i=0;i<=n;i++){cx.beginPath();cx.moveTo(i*w,0);cx.lineTo(i*w,cv.height);cx.stroke();cx.beginPath();cx.moveTo(0,i*w);cx.lineTo(cv.width,i*w);cx.stroke();}
if(s.trail&&s.trail.length>1){cx.beginPath();s.trail.forEach((p,i)=>{const q=pt(p);i?cx.lineTo(q[0],q[1]):cx.moveTo(q[0],q[1])});cx.strokeStyle='#238be8';cx.lineWidth=3;cx.stroke();}
if(s.plan&&s.plan.length>1){cx.beginPath();s.plan.forEach((p,i)=>{const q=pt(p);i?cx.lineTo(q[0],q[1]):cx.moveTo(q[0],q[1])});cx.setLineDash([8,6]);cx.strokeStyle='#ff9800';cx.lineWidth=3;cx.stroke();cx.setLineDash([]);}
const q=pt([s.pose.x_mm,s.pose.y_mm]);cx.beginPath();cx.moveTo(q[0],q[1]);cx.lineTo(q[0]+Math.cos(s.pose.heading_rad)*40,q[1]-Math.sin(s.pose.heading_rad)*40);cx.strokeStyle='#e53935';cx.lineWidth=6;cx.stroke();
cx.beginPath();cx.arc(q[0],q[1],9,0,7);cx.fillStyle='#e53935';cx.fill();}
function sen(n,s){const v=s.sensors[n];put(n,v.distance_mm===null?'NO ECHO':Math.round(v.distance_mm)+' mm')}
async function poll(){try{const r=await fetch('/api/state',{cache:'no-store'});const s=await r.json();if(s.grid){draw(s);
put('ext',Math.round(s.extent_mm||3000)+' x '+Math.round(s.extent_mm||3000)+' mm shown, 100 mm cells'+(s.mode==='GENERAL MAPPING'?' (start = middle, +x = start heading)':', start spot bottom-left'));put('xy',s.pose.x_mm.toFixed(0)+' / '+s.pose.y_mm.toFixed(0));put('hd',(s.pose.heading_rad*180/Math.PI).toFixed(1)+'°');put('turns',s.turns);
sen('front',s);sen('left',s);sen('right',s);put('walls',s.wall_cells);put('counts',JSON.stringify(s.counts));put('scale',s.odometry_scale);}
put('mode',s.mode);put('phase',s.motion_phase||'-');put('el',s.elapsed_s??'-');put('status',s.status);put('upd',new Date().toLocaleTimeString());
el('conn').textContent='LIVE';el('conn').classList.add('live');}catch(e){el('conn').textContent='RECONNECTING';el('conn').classList.remove('live');}}
poll();setInterval(poll,300);
</script></body></html>"""


_DASH: dict = {"httpd": None, "tele": None}


def start_dashboard(cfg: Config, tele: Telemetry):
    """One dashboard for the whole session: a second run re-uses it."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    _DASH["tele"] = tele
    if _DASH["httpd"] is not None:
        print(f"Live dashboard: http://<robot-ip>:{cfg.web_dashboard_port}  (find the IP with: hostname -I)")
        return _DASH["httpd"]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            route = self.path.split("?", 1)[0]
            if route in ("/", "/index.html"):
                body, ctype = _DASHBOARD_HTML.encode(), "text/html; charset=utf-8"
            elif route == "/api/state":
                body, ctype = _DASH["tele"].get().encode(), "application/json"
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_a) -> None:
            return

    try:
        httpd = ThreadingHTTPServer(("0.0.0.0", cfg.web_dashboard_port), Handler)
    except OSError:
        print(f"(live dashboard not started: port {cfg.web_dashboard_port} busy - another copy of this "
              f"program is probably running: 'sudo systemctl stop terra' / close the other terminal)")
        return None
    httpd.daemon_threads = True
    _DASH["httpd"] = httpd
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"Live dashboard: http://<robot-ip>:{cfg.web_dashboard_port}  (find the IP with: hostname -I)")
    return httpd


# =============================================================================
# 11. CALIBRATION AND CHECKS (hardware)
# =============================================================================

def _save_calibration(cal: MotorCalibration, source: str, extra: Optional[dict] = None) -> None:
    data = {
        "format_version": 3,
        "mapping_version": 3,
        "wheel_diameter_mm": 40.0,
        "wheel_track_mm": 120.0,
        "counts_per_rev": dict(cal.counts_per_rev),
        "encoder_forward_sign": dict(cal.encoder_forward_sign),
        "encoder_gpio": {s: list(ENCODER_PINS[s]) for s in ("left", "right")},
        "encoder_logical_source": dict(cal.encoder_logical_source),
        "motor_channel_for_logical_side": {"left": "A", "right": "B"},
        "motor_forward_invert": dict(cal.motor_forward_invert),
        "speed_curve_source": source,
        "speed_curves": {k: [{"pwm": p, "speed_mm_s": v} for v, p in pts] for k, pts in cal.speed_curves.items()},
        "floor_pwm": dict(cal.floor_pwm),
        "encoder_mode": dict(getattr(cal, "encoder_mode", {})),
        "motor_swap": bool(getattr(cal, "motor_swap", False)),
        "saved_by": f"terra_incognita {VERSION}",
    }
    if extra:
        data.update(extra)
    tmp = CALIBRATION_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(CALIBRATION_PATH)
    print(f"Saved {CALIBRATION_PATH.name}")


def calibrate_encoders(cfg: Config) -> None:
    """Hand-rotation counts/rev + wheel->raw-channel map + motor polarity pulse
    (same procedure as the previous program, so results are comparable)."""
    print("\n=== ENCODER + MOTOR DIRECTION CALIBRATION ===")
    print("Raise the robot so BOTH wheels are clear of the floor. Motors are OFF while you turn wheels.")
    input("ENTER when ready...")
    try:
        old = load_calibration()
    except Exception:
        old = MotorCalibration.default()
    hw = HardwareRobot(cfg, MotorCalibration.default(), cfg.gpio_backend)
    try:
        hw.motors.enable(False)
        cpr, sign, source = {}, {}, {}
        mode_single = {}
        for side in ("left", "right"):
            mags, signs, srcs = [], [], []
            print(f"\n--- PHYSICAL {side.upper()} WHEEL ---  (FORWARD = top of the tyre moves towards the front)")
            for trial in (1, 2):
                input(f" trial {trial}/2: ENTER to zero the counters...")
                for d in hw.dec.values():
                    d.reset()
                input(" turn ONLY this wheel exactly ONE revolution FORWARD, then ENTER...")
                eq = {k: hw.dec[k].edges_equiv() for k in ("left", "right")}
                src = max(eq, key=lambda k: eq[k])
                oth = "right" if src == "left" else "left"
                mag = eq[src]
                q, ea, eb, _err = hw.dec[src].snapshot()
                good = hw.dec[src].quad_ok()
                print(f"   encoder BCM{ENCODER_PINS[src][0]}/{ENCODER_PINS[src][1]}: edges A={ea} B={eb}, "
                      f"quad {q:+d}  ({'both phases OK' if good else 'ONE PHASE ONLY - single-channel counting'})")
                if mag < 100:
                    raise RuntimeError("fewer than 100 counts - check encoder power/signals")
                if eq[oth] > max(12, 0.2 * mag):
                    raise RuntimeError("both encoder channels moved - turn only one wheel")
                if not good:
                    mode_single[src] = True
                mags.append(mag)
                signs.append((1 if q > 0 else -1) if good else 1)
                srcs.append(src)
            if len(set(srcs)) != 1 or len(set(signs)) != 1:
                raise RuntimeError("inconsistent trials - repeat carefully")
            if abs(mags[0] - mags[1]) / max(mags) > 0.12:
                raise RuntimeError(f"trials differ too much ({mags}) - repeat")
            cpr[side], sign[side], source[side] = int(round(sum(mags) / 2)), signs[0], srcs[0]
            print(f"   {side}: {cpr[side]} counts/rev, raw channel {source[side]}, sign {sign[side]:+d}")
        if set(source.values()) != {"left", "right"}:
            raise RuntimeError(f"both wheels mapped to the same raw channel: {source}")
        cal = MotorCalibration(cpr, sign, source, {"left": False, "right": False}, old.speed_curves,
                               old.measured_curves, dict(old.floor_pwm))
        cal.encoder_mode = {ch: ("single" if mode_single.get(ch) else "auto") for ch in ("left", "right")}
        cal.motor_swap = bool(getattr(old, "motor_swap", False))
        hw.cal = cal
        hw.motors.cal = cal
        print("\nBrief low-power pulse on each motor (wheels must still be raised)...")
        input("ENTER to pulse the motors...")
        hw.motors.enable(True)
        for side in ("left", "right"):
            src = source[side]
            oth = "right" if src == "left" else "left"
            done = False
            for duty in (38.0, 45.0, 52.0):
                hw.motors.brake_all()
                time.sleep(0.15)
                for d in hw.dec.values():
                    d.reset()
                hw.motors.set(side, duty)
                time.sleep(0.35)
                hw.motors.brake_all()
                time.sleep(0.15)
                e_t, e_o = hw.dec[src].edges_equiv(), hw.dec[oth].edges_equiv()
                if e_t >= 8:
                    if e_o > max(8, 0.3 * e_t):
                        raise RuntimeError(f"{side} motor also moved the other wheel's encoder - "
                                           "use menu 4 -> p to confirm the pinout")
                    if mode_single.get(src):
                        ans = input(f"   Did the {side.upper()} wheel turn FORWARD (top of tyre towards the front)? [y/n]: ")
                        cal.motor_forward_invert[side] = ans.strip().lower().startswith("n")
                    else:
                        dt_ = hw.dec[src].read()
                        cal.motor_forward_invert[side] = (dt_ * sign[side]) < 0
                    print(f"   {side}: invert={cal.motor_forward_invert[side]}")
                    done = True
                    break
            if not done:
                raise RuntimeError(f"{side} wheel did not move - check battery, STBY, wiring")
        _save_calibration(cal, "measured_raised_wheels" if cal.measured_curves else "provisional_nominal_profile")
    finally:
        hw.close()


def calibrate_speed_curves(cfg: Config) -> None:
    """PWM -> wheel speed for each wheel and direction (wheels raised)."""
    cal = load_calibration()
    print("\n=== MOTOR SPEED CURVES === Raise the robot: wheels must spin freely.")
    input("ENTER to start (about 40 s)...")
    hw = HardwareRobot(cfg, cal, cfg.gpio_backend)
    print("  " + hw.verify_encoders())
    try:
        curves = {}
        for side in ("left", "right"):
            for direction, sgn in (("forward", 1), ("reverse", -1)):
                pts = []
                for pwm in (18, 22, 26, 30, 35, 40, 45, 50, 55, 60, 70, 80, 90):
                    if pwm > cfg.max_pwm:
                        break
                    hw.motors.set(side, sgn * pwm)
                    time.sleep(0.35)
                    hw.read_wheels()
                    t0 = time.monotonic()
                    time.sleep(0.5)
                    dl, dr = hw.read_wheels()
                    d = (dl if side == "left" else dr) * sgn
                    speed = d / (time.monotonic() - t0)
                    print(f"   {side:5s} {direction:7s} PWM {pwm:3d}% -> {speed:6.1f} mm/s")
                    if speed > 8.0:
                        pts.append((speed, float(pwm)))
                hw.motors.brake_all()
                time.sleep(0.3)
                if len(pts) < 3:
                    raise RuntimeError(f"{side} {direction}: not enough motion - check the motor")
                # loaded floor speed is lower than raised speed: keep a margin
                curves[f"{side}_{direction}"] = sorted((0.85 * v, p) for v, p in pts)
        cal.speed_curves = curves
        cal.measured_curves = True
        _save_calibration(cal, "measured_raised_wheels")
        top = min(c[-1][0] for c in curves.values())
        print(f"Slowest wheel reaches ~{top:.0f} mm/s at {cfg.max_pwm:.0f}% PWM.")
        if top < cfg.cruise_mm_s + 10:
            print(f"NOTE: cruise_mm_s ({cfg.cruise_mm_s:.0f}) is close to the top speed; "
                  "the run will be slower than planned. Raise max_pwm only if the motors are rated for it.")
    finally:
        hw.close()


def sensor_check(cfg: Config) -> None:
    """Live readings + guided measurement of the transducer offsets."""
    try:
        cal = load_calibration()
    except Exception:
        cal = MotorCalibration.default()
    hw = HardwareRobot(cfg, cal, cfg.gpio_backend)
    sens, est = SensorBank(), PoseEstimator(cfg, 0, 0, 0)
    sched = PingScheduler()

    def sample(seconds: float) -> None:
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            now = time.monotonic()
            hw.read_wheels()
            for rd in hw.sonar_cycle(sched.next({"front": 1, "left": 1, "right": 1}), now):
                sens.add(rd.name, rd.d, rd.t, est.snapshot())
            time.sleep(cfg.tick_s)

    try:
        print(f"\nGPIO backend: {hw.backend.name}.  Ctrl+C to stop the live view.")
        try:
            while True:
                sample(0.5)
                vals = {n: sens.last(n).d if sens.last(n) else None for n in SENSORS}
                txt = "  ".join(f"{n}={'----' if v is None else f'{v:6.0f}'}" for n, v in vals.items())
                cc = hw._counts()
                l, r = int(cc["left"]), int(cc["right"])
                print(f"\r{txt} mm | enc L={l:+7d} R={r:+7d} err={hw.encoder_errors()} | "
                      f"button={'DOWN' if hw.button_pressed() else 'up  '}   ", end="", flush=True)
        except KeyboardInterrupt:
            print()
        updates = {}
        if input("Check which side sensor is which? [y/N] ").strip().lower() == "y":
            input("Hold a hand or a book about 10 cm from the robot's LEFT side (nothing near the right). ENTER...")
            sens = SensorBank()
            sample(1.5)
            l, r = sens.median_after("left", 0, 5), sens.median_after("right", 0, 5)
            print(f"   left sensor reads {l}, right sensor reads {r}")
            if l is not None and l < 250 and (r is None or r > 350):
                print("   OK - left and right are correct.")
            elif r is not None and r < 250 and (l is None or l > 350):
                print("   Left and right are CROSSED - will be swapped in software.")
                updates["swap_side_sonars"] = not cfg.swap_side_sonars
                hw.swap_side_sonars()
            else:
                print("   Inconclusive - make sure only the left side has something close.")
        if input("Measure the sensor offsets now? [y/N] ").strip().lower() == "y":
            updates.update(_measure_offsets(cfg, sens, sample))
        if updates:
            print(f"Measured: {updates}")
            if input("Save to terra_config.json? [y/N] ").strip().lower() == "y":
                save_config_values(updates)
    finally:
        hw.close()


def _measure_offsets(cfg: Config, sens: SensorBank, sample) -> dict:
    updates = {}
    for _ in (0,):
        input("Put the CENTRE MARK exactly 200 mm from a flat wall, FRONT sensor facing it. ENTER...")
        sens.hist = {n: deque(maxlen=60) for n in SENSORS}
        sample(1.5)
        f = sens.median_after("front", 0, 9)
        if f:
            updates["front_sensor_x_mm"] = round(200.0 - f, 1)
        input("Now turn it so the RIGHT sensor faces the wall, centre mark 200 mm from it. ENTER...")
        sens.hist = {n: deque(maxlen=60) for n in SENSORS}
        sample(1.5)
        r = sens.median_after("right", 0, 9)
        if r:
            updates["side_sensor_y_mm"] = round(200.0 - r, 1)
    return updates


def floor_test(cfg: Config) -> None:
    """Straight 1000 mm and a 360 deg pivot by encoders; you report reality."""
    cal = load_calibration()
    hw = HardwareRobot(cfg, cal, cfg.gpio_backend)
    print("  " + hw.verify_encoders())
    est = PoseEstimator(cfg, 0.0, 0.0, 0.0)
    shaper = CommandShaper(cfg)
    try:
        print("\n=== FLOOR TEST ===  Needs ~1.3 m of clear floor in front of the robot.")
        input("Mark the floor at the centre mark, then ENTER to drive 1000 mm...")
        t_next = time.monotonic()
        while est.x < 1000.0:
            dl, dr = hw.read_wheels()
            est.predict(dl, dr)
            v = min(cfg.cruise_mm_s, 30 + 0.5 * (1000.0 - est.x))
            w = clamp(2.0 * wrap(0.0 - est.th), -0.6, 0.6)
            hw.command(*shaper.shape(v, w, cfg.tick_s, est.track / 2))
            t_next += cfg.tick_s
            hw.sleep_until(t_next)
        hw.brake()
        time.sleep(0.5)
        try:
            actual = float(input("Measured straight distance in mm (ENTER to skip): ") or "nan")
        except ValueError:
            actual = float("nan")
        updates = {}
        if math.isfinite(actual) and 800 < actual < 1200:
            updates["wheel_diameter_mm"] = round(cfg.wheel_diameter_mm * actual / 1000.0, 3)
        try:
            side = float(input("How far did it end up LEFT (+mm) or RIGHT (-mm) of the straight line "
                               "(ENTER to skip)? ") or "nan")
        except ValueError:
            side = float("nan")
        if math.isfinite(side) and abs(side) < 250:
            # constant curvature from a wheel-size mismatch: offset = c * L^2 / 2
            q = cfg.wheel_ratio * (1.0 + side * est.track / 1000.0 ** 2)
            updates["wheel_ratio"] = round(clamp(q, 0.95, 1.05), 5)
        input("ENTER to pivot 360 degrees LEFT (watch where it stops)...")
        target = 2 * math.pi
        turned, th_prev = 0.0, est.th
        t_next = time.monotonic()
        while turned < target - math.radians(1.5):
            dl, dr = hw.read_wheels()
            est.predict(dl, dr)
            turned += wrap(est.th - th_prev)
            th_prev = est.th
            w = clamp(cfg.pivot_gain * (target - turned), cfg.pivot_rate_min, cfg.pivot_rate_max)
            hw.command(*shaper.shape(0.0, w, cfg.tick_s, est.track / 2))
            t_next += cfg.tick_s
            hw.sleep_until(t_next)
        hw.brake()
        try:
            real = float(input("How many degrees did it REALLY turn (e.g. 330 if it stopped 30 short)? ") or "nan")
        except ValueError:
            real = float("nan")
        if math.isfinite(real) and 250 < real < 450:
            updates["track_scale"] = round(cfg.track_scale * 360.0 / real, 4)
        print(f"Suggested updates: {updates}")
        if updates and input("Save to terra_config.json? [y/N] ").strip().lower() == "y":
            save_config_values(updates)
    finally:
        hw.close()


def calibrate_breakaway(cfg: Config) -> None:
    """Minimum PWM that really moves the robot ON THE FLOOR (straight and
    pivot).  Every motor command is lifted to at least this value, so the
    robot is never sent a command too small to execute."""
    cal = load_calibration()
    print("\n=== MINIMUM MOTOR COMMAND (on the floor) ===")
    print("Robot ON THE FLOOR with ~20 cm free in front.  It creeps forward, then turns a little.")
    input("ENTER to start...")
    hw = HardwareRobot(cfg, cal, cfg.gpio_backend)
    print("  " + hw.verify_encoders())
    found = {}
    try:
        for kind in ("straight", "pivot"):
            hit = None
            for pwm in range(12, int(cfg.max_pwm) + 1, 1):
                for side in ("left", "right"):
                    sgn = -1 if (kind == "pivot" and side == "left") else 1
                    fwd = sgn > 0
                    if cal.motor_forward_invert[side]:
                        fwd = not fwd
                    hw.motors.b.write(MOTOR_PINS[side]["in1"], 1 if fwd else 0)
                    hw.motors.b.write(MOTOR_PINS[side]["in2"], 0 if fwd else 1)
                    hw.motors.b.pwm(MOTOR_PINS[side]["pwm"], float(pwm))
                hw.read_wheels()
                time.sleep(0.18)
                dl, dr = hw.read_wheels()
                if abs(dl) > 1.5 and abs(dr) > 1.5:      # both wheels really turning
                    hit = pwm
                    break
            hw.motors.brake_all()
            time.sleep(0.5)
            if hit is None:
                print(f"   {kind}: the robot did not move even at {cfg.max_pwm:.0f}% - check battery/motors")
                continue
            found[kind] = float(min(cfg.max_pwm, hit + 3))        # small margin above break-away
            print(f"   {kind:8s}: moves at {hit}% PWM -> minimum command {found[kind]:.0f}%")
        if found:
            cal.floor_pwm.update(found)
            _save_calibration(cal, "measured_raised_wheels" if cal.measured_curves else "provisional_nominal_profile")
    finally:
        hw.close()


def confirm_pinout(cfg: Config) -> None:
    """You confirm, by looking, which encoder and which motor channel belong to the
    LEFT and RIGHT wheel, and which way each motor turns.  Saved to motor_calibration.json."""
    print("\n=== CONFIRM PINOUT (left / right wheel, encoders, motor directions) ===")
    print("Raise the robot so BOTH wheels spin freely.  LEFT/RIGHT = as seen from behind the robot,")
    print("looking the way it drives.  FORWARD = top of the tyre moves towards the front.")
    input("ENTER when ready...")
    try:
        cal = load_calibration()
    except Exception:
        cal = MotorCalibration.default()
    hw = HardwareRobot(cfg, cal, cfg.gpio_backend)
    names = {ch: f"BCM{ENCODER_PINS[ch][0]}/BCM{ENCODER_PINS[ch][1]}" for ch in ("left", "right")}
    try:
        # ---------------- encoders, by hand, motors off ----------------
        hw.motors.enable(False)
        source, sign, mode = {}, {}, {}
        for wheel in ("left", "right"):
            while True:
                for d in hw.dec.values():
                    d.reset()
                input(f"\nTurn ONLY the {wheel.upper()} wheel FORWARD by hand, about 2 turns, then ENTER...")
                snap = {ch: hw.dec[ch].snapshot() for ch in ("left", "right")}
                for ch in ("left", "right"):
                    q, ea, eb, _ = snap[ch]
                    print(f"   encoder {names[ch]:15s}: phase A {ea:5d} edges, phase B {eb:5d} edges, decoded {q:+6d}")
                eq = {ch: hw.dec[ch].edges_equiv() for ch in ("left", "right")}
                ch = max(eq, key=lambda c: eq[c])
                oth = "right" if ch == "left" else "left"
                if eq[ch] < 40:
                    print("   Hardly any edges on either encoder - check encoder power (3.3 V) and wires. Try again.")
                    if input("   Try again? [Y/n]: ").strip().lower().startswith("n"):
                        raise RuntimeError("no encoder signal")
                    continue
                if eq[oth] > 0.3 * eq[ch]:
                    print("   Both encoders moved - turn only one wheel. Try again.")
                    continue
                good = hw.dec[ch].quad_ok()
                print(f"   -> the {wheel.upper()} wheel is on encoder {names[ch]}"
                      f"  ({'both phases OK' if good else 'only ONE phase works: will count single-channel edges'})")
                ans = input("   Correct? [Y/n]: ").strip().lower()
                if ans.startswith("n"):
                    pick = input(f"   Which pins is the {wheel.upper()} wheel encoder on?  1 = {names['left']}   "
                                 f"2 = {names['right']} : ").strip()
                    ch = "left" if pick == "1" else "right"
                    good = hw.dec[ch].quad_ok()
                source[wheel] = ch
                q = hw.dec[ch].read()
                sign[wheel] = (1 if q > 0 else -1) if (good and q != 0) else 1
                mode[ch] = "auto" if good else "single"
                break
        if source["left"] == source["right"]:
            raise RuntimeError("both wheels were assigned the same encoder - run p again")
        cal.encoder_logical_source = dict(source)
        cal.encoder_forward_sign = dict(sign)
        cal.encoder_mode = dict(mode)
        print(f"\nEncoders: LEFT wheel = {names[source['left']]}, RIGHT wheel = {names[source['right']]}")

        # ---------------- motors, you watch the wheels ----------------
        hw.motors.enable(True)
        old_inv = dict(cal.motor_forward_invert)
        old_swap = bool(getattr(cal, "motor_swap", False))
        result = {}
        for cmd in ("left", "right"):
            while True:
                input(f"\nENTER: one wheel turns for 1 second (command '{cmd}' forward)...")
                t_end = time.monotonic() + 1.0
                while time.monotonic() < t_end:
                    hw.motors.set(cmd, 45.0)
                    time.sleep(0.02)
                hw.motors.brake_all()
                print("   Which wheel turned, and which way?")
                a = input("   1 = LEFT forward   2 = LEFT backward   3 = RIGHT forward   4 = RIGHT backward   "
                          "5 = repeat : ").strip()
                if a in ("1", "2", "3", "4"):
                    result[cmd] = ("left" if a in ("1", "2") else "right", a in ("1", "3"))
                    break
        if result["left"][0] == result["right"][0]:
            raise RuntimeError("both commands turned the same wheel - check the TB6612 wiring")
        new_inv = {}
        swap = old_swap
        for cmd, (wheel, fwd) in result.items():
            new_inv[wheel] = old_inv[cmd] if fwd else (not old_inv[cmd])
            if wheel != cmd:
                swap = not old_swap
        cal.motor_forward_invert = new_inv
        cal.motor_swap = swap
        hw.motors.cal = cal
        input("\nENTER: BOTH wheels should now turn FORWARD for 1 second...")
        t_end = time.monotonic() + 1.0
        while time.monotonic() < t_end:
            hw.motors.set("left", 45.0)
            hw.motors.set("right", 45.0)
            time.sleep(0.02)
        hw.motors.brake_all()
        ok = not input("   Did both turn forward? [Y/n]: ").strip().lower().startswith("n")
        if not ok:
            raise RuntimeError("not confirmed - nothing saved, run p again")
        # encoder check while the motors run (catches a wrong counting direction)
        for side in ("left", "right"):
            d0 = hw._counts()[side]
            t_end = time.monotonic() + 0.6
            while time.monotonic() < t_end:
                hw.motors.set(side, 45.0)
                time.sleep(0.02)
                hw._counts()
            hw.motors.brake_all()
            time.sleep(0.2)
            dd = hw._counts()[side] - d0
            if mode[source[side]] != "single" and dd < 0:
                cal.encoder_forward_sign[side] = -cal.encoder_forward_sign[side]
                dd = -dd
            print(f"   {side}: {dd:+.0f} counts while driving forward " + ("OK" if dd > 20 else "(LOW - check encoder)"))
        _save_calibration(cal, "measured_raised_wheels" if cal.measured_curves else "provisional_nominal_profile")
        print(f"Pinout confirmed: motor channels {'SWAPPED in software' if swap else 'A=left, B=right'}, "
              f"invert {new_inv}, encoders {source}, modes {mode}")
    finally:
        hw.close()



def calibration_menu(cfg: Config) -> None:
    while True:
        print("\nCALIBRATION & CHECKS")
        print(" p. CONFIRM PINOUT: which wheel / encoder / motor is left and right   [do first]")
        print(" a. Encoders + motor directions (wheels raised)")
        print(" b. Motor speed curves (wheels raised)")
        print(" c. Live sensor / encoder / button check + sensor offsets")
        print(" d. Floor test: 1000 mm straight + 360 deg pivot (distance, drift, turn)")
        print(" e. Minimum motor command on the floor (break-away PWM)")
        print(" x. Back")
        c = input("Select: ").strip().lower()
        try:
            if c == "p":
                confirm_pinout(cfg)
            elif c == "a":
                calibrate_encoders(cfg)
            elif c == "b":
                calibrate_speed_curves(cfg)
            elif c == "c":
                sensor_check(cfg)
            elif c == "d":
                floor_test(cfg)
            elif c == "e":
                calibrate_breakaway(cfg)
            elif c in ("x", "0", ""):
                return
            cfg = load_config()
        except KeyboardInterrupt:
            print("\n(cancelled)")
        except Exception as exc:
            print(f"\nFAILED: {type(exc).__name__}: {exc}")


# =============================================================================
# 10. SIMULATOR (self-test on RANDOM legal arenas - no layout is stored)
# =============================================================================

class SimWorld:
    """Random arena that follows the Arena Specification rules: centred
    1400 mm inner square, 400 x 100 obstacles attached at right angles to an
    outer wall or the inner square, >= 300 mm clear gaps."""

    def __init__(self, cfg: Config, seed: int, n_obstacles: Optional[int] = None):
        rng = random.Random(seed)
        A, cs, n = cfg.arena_mm, cfg.cell_mm, cfg.grid_n
        self.cfg, self.A, self.N = cfg, A, n
        self.truth = np.zeros((n, n), dtype=np.uint8)
        lo = int(round((A - cfg.inner_side_mm) / 2 / cs))
        hi = n - lo
        self.truth[lo:hi, lo:hi] = 1
        self.rects = [(lo * cs, lo * cs, hi * cs, hi * cs)]
        L = int(cfg.obstacle_len_mm / cs)
        cands = []
        for k in range(3, n - 3):
            cands += [[(r, k) for r in range(0, L)], [(r, k) for r in range(n - L, n)],
                      [(k, c) for c in range(0, L)], [(k, c) for c in range(n - L, n)]]
        for c in range(lo, hi):
            cands += [[(r, c) for r in range(lo - L, lo)], [(r, c) for r in range(hi, hi + L)]]
            cands += [[(c, cc) for cc in range(lo - L, lo)], [(c, cc) for cc in range(hi, hi + L)]]
        rng.shuffle(cands)
        target = n_obstacles if n_obstacles is not None else rng.randint(4, 10)
        chosen: list = []
        s = cfg.start_spot_cells
        for cells in cands:
            if len(chosen) >= target:
                break
            if any(r < s + 0 and c < s + 0 for r, c in cells):
                continue
            ok = True
            for other in chosen:
                gap = min(max(abs(r1 - r2), abs(c1 - c2)) for r1, c1 in cells for r2, c2 in other)
                if gap < 4:
                    ok = False
                    break
            if ok:
                chosen.append(cells)
        for cells in chosen:
            rs = [r for r, _ in cells]
            cs_ = [c for _, c in cells]
            for r, c in cells:
                self.truth[r, c] = 1
            self.rects.append((min(cs_) * cs, min(rs) * cs, (max(cs_) + 1) * cs, (max(rs) + 1) * cs))
        self.obstacles = chosen
        self.truth[:s, :s] = 0
        # echo-generating corner points
        self.convex = []
        for (x0, y0, x1, y1) in self.rects:
            for px, py in ((x0, y0), (x0, y1), (x1, y0), (x1, y1)):
                if 1.0 < px < A - 1.0 and 1.0 < py < A - 1.0:
                    self.convex.append((px, py))
        self.concave = [(0.0, 0.0), (A, 0.0), (0.0, A), (A, A)]

    def ray(self, sx: float, sy: float, ang: float) -> tuple[float, float]:
        """First surface hit: (distance, outward normal angle of that face)."""
        dx, dy = math.cos(ang), math.sin(ang)
        best_t, best_n = 1e9, 0.0
        A = self.A
        if dx > 1e-9:
            t = (A - sx) / dx
            if t < best_t:
                best_t, best_n = t, math.pi
        elif dx < -1e-9:
            t = -sx / dx
            if t < best_t:
                best_t, best_n = t, 0.0
        if dy > 1e-9:
            t = (A - sy) / dy
            if t < best_t:
                best_t, best_n = t, -math.pi / 2
        elif dy < -1e-9:
            t = -sy / dy
            if t < best_t:
                best_t, best_n = t, math.pi / 2
        for (x0, y0, x1, y1) in self.rects:
            if abs(dx) > 1e-9:
                tx1, tx2 = (x0 - sx) / dx, (x1 - sx) / dx
                nx = (math.pi, 0.0) if dx > 0 else (0.0, math.pi)
                if tx1 > tx2:
                    tx1, tx2 = tx2, tx1
            else:
                if not (x0 <= sx <= x1):
                    continue
                tx1, tx2, nx = -1e9, 1e9, (0.0, 0.0)
            if abs(dy) > 1e-9:
                ty1, ty2 = (y0 - sy) / dy, (y1 - sy) / dy
                ny = (-math.pi / 2, math.pi / 2) if dy > 0 else (math.pi / 2, -math.pi / 2)
                if ty1 > ty2:
                    ty1, ty2 = ty2, ty1
            else:
                if not (y0 <= sy <= y1):
                    continue
                ty1, ty2, ny = -1e9, 1e9, (0.0, 0.0)
            t_in, t_out = max(tx1, ty1), min(tx2, ty2)
            if t_in <= t_out and t_in > 0 and t_in < best_t:
                best_t = t_in
                best_n = nx[0] if tx1 >= ty1 else ny[0]
        return best_t, best_n

    def mirror_y(self) -> None:
        """Flip the arena top-to-bottom (test: robot put down with the wall on its LEFT)."""
        A = self.A
        self.truth = np.ascontiguousarray(self.truth[::-1])
        self.rects = [(x0, A - y1, x1, A - y0) for (x0, y0, x1, y1) in self.rects]
        self.convex = [(px, A - py) for px, py in self.convex]

    def inside_wall(self, x: float, y: float) -> bool:
        if x < 0 or y < 0 or x > self.A or y > self.A:
            return True
        for (x0, y0, x1, y1) in self.rects:
            if x0 < x < x1 and y0 < y < y1:
                return True
        return False


class SimRobot(DriveMixin):
    """Same API as HardwareRobot.  Models what made the old robot fail:
    wheel-size error, skid during pivots, HC-SR04 cone with specular loss at
    oblique incidence, corner echoes, drop-outs - and REAL DC gear-motors:
    commands go through the same WheelController as on the robot and the
    simulated motor has a dead band (no motion below ~25-40 % PWM), a higher
    static break-away, extra scrub in pivots and a gain that does NOT match
    the nominal calibration curve."""
    is_sim = True

    def __init__(self, cfg: Config, world: SimWorld, seed: int, harsh: bool = False,
                 wiring_swapped: bool = False, start: Optional[tuple] = None,
                 cal: Optional[MotorCalibration] = None):
        rng = random.Random(seed * 7919 + 1)
        self.wiring_swapped = wiring_swapped
        self.rng, self.cfg, self.world = rng, cfg, world
        self.t = 0.0
        if start is None:
            self.x = cfg.lane_mm + rng.uniform(-4, 4)
            self.y = cfg.lane_mm + rng.uniform(-4, 4)
            self.th = math.radians(rng.uniform(-1.5, 1.5))
        else:
            self.x, self.y, self.th = start
        e = 0.03 if harsh else 0.015
        self.k = {"left": 1 + rng.uniform(-e, e), "right": 1 + rng.uniform(-e, e)}
        self.track_true = cfg.track_eff * rng.uniform(1.03, 1.22 if harsh else 1.14)
        self.mount_err = {n: rng.uniform(-3, 3) for n in SENSORS}
        ye = 5.0 if harsh else 3.0
        self.yaw_err = {n: math.radians(rng.uniform(-ye, ye)) for n in SENSORS}
        self.v = {"left": 0.0, "right": 0.0}
        self.vg = {"left": 0.0, "right": 0.0}       # ground speed (differs from v when slipping)
        self.a_trac = rng.uniform(450.0, 800.0) if harsh else rng.uniform(650.0, 1000.0)
        self.duty = {"left": 0.0, "right": 0.0}
        self.acc = {"left": 0.0, "right": 0.0}
        self.enc_acc = {"left": 0.0, "right": 0.0}
        self.dt, self.t_prev = cfg.tick_s, 0.0
        # motor model (per wheel, per direction)
        hi = 1.25 if harsh else 1.0
        self.dead = {s: {d: rng.uniform(24.0, 34.0 * hi) for d in (1, -1)} for s in ("left", "right")}
        self.breakaway = {s: rng.uniform(3.0, 8.0 * hi) for s in ("left", "right")}
        self.pivot_dead = rng.uniform(4.0, 10.0 * hi)
        self.kv = {s: 3.18 * rng.uniform(0.70 if harsh else 0.78, 1.0) for s in ("left", "right")}
        self.faults: list = []
        self.last_ping_t = -1.0          # (t0, t1, kind): "snag" | "wheel" | "deaf"
        self.idle_spans: list = []
        self._idle_run, self._idle_start = 0.0, 0.0
        self._init_drive(cfg, cal or MotorCalibration.default())
        self.pending: list[Reading] = []
        self.contacts = 0
        self.in_contact = False
        self.drop = 0.04 if harsh else 0.02
        self.truth_path: list[tuple[float, float]] = []

    def now(self) -> float:
        return self.t

    def read_wheels(self) -> tuple[float, float]:
        d = {s: self.acc[s] for s in ("left", "right")}
        self.acc = {"left": 0.0, "right": 0.0}
        dt = max(1e-3, self.t - self.t_prev)
        for side, scale in getattr(self, "enc_fault", {}).items():     # weak / dead encoder (test only)
            d[side] *= scale
        d = self._fill_slave(d, dt)
        for s in d:
            self.speed[s] = 0.5 * self.speed[s] + 0.5 * d[s] / dt
        self.t_prev, self.dt = self.t, dt
        return d["left"], d["right"]

    def _apply_duty(self, side: str, duty: float) -> None:
        self.duty[side] = clamp(duty, -self.cfg.max_pwm, self.cfg.max_pwm)

    def button_pressed(self) -> bool:
        return False

    def encoder_errors(self) -> int:
        return 0

    def swap_side_sonars(self) -> None:
        self.wiring_swapped = not self.wiring_swapped

    def close(self) -> None:
        pass

    def _body_hits(self, x: float, y: float, th: float) -> bool:
        h = self.cfg.robot_half_mm
        c, s = math.cos(th), math.sin(th)
        for i in range(-5, 6):
            u = h * i / 5.0
            for (a, b) in ((h, u), (-h, u), (u, h), (u, -h)):
                if self.world.inside_wall(x + a * c - b * s, y + a * s + b * c):
                    return True
        return False

    def _physics(self, dt: float) -> None:
        rng = self.rng
        travel, enc = {}, {}
        pivot = self.duty["left"] * self.duty["right"] < 0
        for side in ("left", "right"):
            duty = self.duty[side]
            u, sg = abs(duty), (1 if duty > 0 else -1)
            if u < 0.5:
                tgt, tau = 0.0, 0.03                     # short brake
            else:
                dead = self.dead[side][sg] + (self.pivot_dead if pivot else 0.0)
                moving = abs(self.v[side]) > 6.0 and self.v[side] * sg > 0
                need = dead if moving else dead + self.breakaway[side]
                if u < need:
                    tgt, tau = 0.0, 0.05                 # dead band: the motor hums, nothing moves
                else:
                    tgt, tau = sg * self.kv[side] * (u - dead), 0.08
            self.v[side] += (tgt - self.v[side]) * min(1.0, dt / tau)
            if abs(self.v[side]) < 1.0 and tgt == 0.0:
                self.v[side] = 0.0
            for (f0, f1, kind) in self.faults:
                if f0 <= self.t < f1 and (kind == "snag" or (kind == "wheel" and side == "left")):
                    self.v[side] = 0.0          # caught / jammed: the wheel cannot turn
            # TYRE GRIP: the ground speed can only change as fast as the grip allows;
            # beyond that the wheel spins (the encoder counts, the robot does not move)
            lim = self.a_trac * (0.7 if pivot else 1.0) * dt
            self.vg[side] += clamp(self.v[side] - self.vg[side], -lim, lim)
            travel[side] = self.vg[side] * dt * (1.0 + rng.gauss(0, 0.01))
            enc[side] = self.v[side] * dt * (1.0 + rng.gauss(0, 0.01))
        if self.v["left"] == 0.0 and self.v["right"] == 0.0:
            if self._idle_run == 0.0:
                self._idle_start = self.t
            self._idle_run += dt
        else:
            if self._idle_run > 0.8:
                self.idle_spans.append((self._idle_start, self._idle_run))
            self._idle_run = 0.0
        dl, dr = travel["left"], travel["right"]
        ds = 0.5 * (dl + dr)
        dth = (dr - dl) / self.track_true + rng.gauss(0, 0.00015)
        mid = self.th + 0.5 * dth
        nx, ny, nth = self.x + ds * math.cos(mid), self.y + ds * math.sin(mid), wrap(self.th + dth)
        if self._body_hits(nx, ny, nth):
            if not self.in_contact:
                self.contacts += 1
                # a real bump knocks the robot round a few degrees (the encoders do not see it)
                kick = math.radians(rng.uniform(2.0, 6.0)) * (1 if rng.random() < 0.5 else -1)
                if not self._body_hits(self.x, self.y, wrap(self.th + kick)):
                    self.th = wrap(self.th + kick)
            self.in_contact = True
            for side in ("left", "right"):       # blocked: the tyres lose grip
                self.vg[side] = 0.0
        else:
            self.in_contact = False
            self.x, self.y, self.th = nx, ny, nth
        self.acc["left"] += enc["left"] / self.k["left"]
        self.acc["right"] += enc["right"] / self.k["right"]

    def sleep_until(self, t_target: float) -> None:
        while self.t < t_target - 1e-9:
            dt = min(0.01, t_target - self.t)
            self._physics(dt)
            self.t += dt
        if not self.truth_path or math.hypot(self.x - self.truth_path[-1][0], self.y - self.truth_path[-1][1]) > 20:
            self.truth_path.append((self.x, self.y))

    def _ping(self, name: str) -> Optional[float]:
        if name == "front" and any(f0 <= self.t < f1 and k == "deaf" for f0, f1, k in self.faults):
            return None
        if self.wiring_swapped and name != "front":
            name = "right" if name == "left" else "left"
        cfg, w, rng = self.cfg, self.world, self.rng
        fx, fy, a = cfg.mount(name)
        if name == "front":
            fx += self.mount_err[name]
        else:
            fy += math.copysign(self.mount_err[name], fy)
        c, s = math.cos(self.th), math.sin(self.th)
        sx, sy = self.x + fx * c - fy * s, self.y + fx * s + fy * c
        ang0 = self.th + a + self.yaw_err[name]          # sensor not perfectly square on its mount
        cands = []
        for i in range(-8, 9):
            ang = ang0 + math.radians(1.875 * i)
            t, normal = w.ray(sx, sy, ang)
            inc = abs(wrap(ang + math.pi - normal))
            if inc < math.radians(9.0):
                cands.append(t)
        for pts, prob in ((w.convex, 0.55), (w.concave, 0.85)):
            for px, py in pts:
                dx, dy = px - sx, py - sy
                d = math.hypot(dx, dy)
                if d < 30 or d > 1600:
                    continue
                if abs(wrap(math.atan2(dy, dx) - ang0)) > math.radians(15.0):
                    continue
                t, _ = w.ray(sx, sy, math.atan2(dy, dx))
                if t < d - 4.0:
                    continue
                p = prob * (math.exp(-d / 500.0) if pts is w.convex else 1.0)
                if rng.random() < p:
                    cands.append(d)
        if not cands or rng.random() < self.drop:
            return None
        d = min(cands) + rng.gauss(0, 2.0)
        if d < 35.0:                       # HC-SR04 near field: nothing, or a nonsense long echo
            return None if rng.random() < 0.6 else rng.uniform(800, 2400)
        if rng.random() < 0.004:
            d = rng.uniform(60, 1500)
        return d if SonarArray.MIN_MM <= d <= SonarArray.MAX_MM else None

    def sonar_cycle(self, fire: Optional[str], now: Optional[float] = None) -> list[Reading]:
        out, self.pending = self.pending, []
        if fire is not None:
            d = self._ping(fire)
            # CROSS-TALK: a ping fired soon after another one can hear its late echoes
            gap = self.t - self.last_ping_t
            p_ghost = 0.10 if gap < 0.055 else 0.008
            if self.rng.random() < p_ghost:
                d = self.rng.uniform(40.0, 700.0)
            self.last_ping_t = self.t
            self.pending.append(Reading(fire, d, self.t if now is None else now))
        return out


def score_map(binary: np.ndarray, truth: np.ndarray) -> dict:
    W = int(truth.sum())
    C = int(((binary == 1) & (truth == 1)).sum())
    F = int(((binary == 1) & (truth == 0)).sum())
    return {"W": W, "C": C, "F": F, "points": round(max(0.0, 70.0 * (C - F) / W), 1)}


def simulate_once(seed: int, harsh: bool = False, verbose: bool = False, cfg: Optional[Config] = None,
                  wiring_swapped: bool = False, enc_fault: Optional[dict] = None,
                  slave: Optional[str] = None, gain: Optional[dict] = None,
                  wall_left: bool = False) -> dict:
    cfg = cfg or Config()
    world = SimWorld(cfg, seed)
    if wiring_swapped and world.truth[2:6, 0:4].any():
        wiring_swapped = False     # something close on the LEFT at the start: a crossed pair
                                   # cannot be told apart there - calibration (menu 4 c) covers it
    start = None
    if wall_left:                  # put down with the start wall on the robot's LEFT
        world.mirror_y()
        rs = random.Random(seed * 31 + 7)
        start = (cfg.lane_mm + rs.uniform(-4, 4), world.A - cfg.lane_mm + rs.uniform(-4, 4),
                 math.radians(rs.uniform(-1.5, 1.5)))
    io = SimRobot(cfg, world, seed, harsh, wiring_swapped, start=start)
    io.enc_fault = dict(enc_fault or {})
    io.slave = slave
    if gain:
        io.enc_gain.update(gain)
    rep = run_competition(io, cfg, use_button=False, quiet=not verbose)
    sc = score_map(rep["binary"], world.truth)
    return {"seed": seed, "result": rep["result"], "time": rep["run_time_s"],
            "final_mm": round(math.hypot(io.x - cfg.lane_mm,
                                         io.y - ((world.A - cfg.lane_mm) if wall_left else cfg.lane_mm)), 1),
            "contacts": io.contacts, **sc, "obstacles": len(world.obstacles),
            "rep": rep, "world": world, "io": io}


def run_self_test(n: int = 12, harsh: bool = False, seed0: int = 1) -> int:
    print(f"Terra Incognita self-test: {n} random legal arenas{' (harsh)' if harsh else ''}")
    rows, fails = [], 0
    for i in range(n):
        r = simulate_once(seed0 + i, harsh, wiring_swapped=(i % 4 == 3), wall_left=(i % 2 == 1))
        ok = r["result"] == "HOME" and r["contacts"] == 0 and r["F"] <= 4 and r["final_mm"] <= 40
        fails += 0 if ok else 1
        rows.append(r)
        print(f"  arena {r['seed']:3d}: {r['result']:18s} map {r['points']:5.1f}/70 "
              f"(C={r['C']:3d} F={r['F']:2d} W={r['W']:3d}, {r['obstacles']} obst)  "
              f"home {r['final_mm']:5.1f} mm  contacts {r['contacts']}  {r['time']:5.1f} s"
              f"{'  [wall on LEFT -> mirrored]' if r['rep'].get('mirrored') else ''}{'  [plugs crossed -> swapped]' if 'CROSSED' in r['rep'].get('wiring_note', '') else ''}"
              f"{'' if ok else '   <-- check'}")
    pts = [r["points"] for r in rows]
    print(f"Mean map score {np.mean(pts):.1f}/70, min {min(pts):.1f}; "
          f"mean home error {np.mean([r['final_mm'] for r in rows]):.1f} mm; "
          f"contacts {sum(r['contacts'] for r in rows)}")
    print("Simulation only - it checks the logic, not the motors or wiring.")
    return 0 if fails == 0 else 1


# ---------------------------------------------------------------- general rooms
class SimRoom(SimWorld):
    """Random room for testing option 2: rectangular or L-shaped, any size,
    with random boxes - NOT the competition arena."""

    def __init__(self, cfg: Config, seed: int):
        rng = random.Random(seed * 31 + 7)
        self.cfg = cfg
        self.A = 20000.0                       # no arena bounds - walls are boxes
        W, H = rng.uniform(1600, 4200), rng.uniform(1600, 4200)
        ox, oy, t = 1000.0, 1000.0, 100.0
        self.room = (ox, oy, ox + W, oy + H)
        rects = [(ox - t, oy - t, ox + W + t, oy), (ox - t, oy + H, ox + W + t, oy + H + t),
                 (ox - t, oy, ox, oy + H), (ox + W, oy, ox + W + t, oy + H)]
        if rng.random() < 0.4 and min(W, H) > 2200:     # L-shape: a solid corner block
            bw, bh = rng.uniform(0.3, 0.5) * W, rng.uniform(0.3, 0.5) * H
            cx = ox + (W - bw if rng.random() < 0.5 else 0.0)
            rects.append((cx, oy + H - bh, cx + bw, oy + H))
        boxes = []
        for _ in range(60):
            if len(boxes) >= rng.randint(1, 6):
                break
            bw, bh = rng.uniform(120, 700), rng.uniform(120, 700)
            x0, y0 = rng.uniform(ox + 380, ox + W - 380 - bw), rng.uniform(oy + 380, oy + H - 380 - bh)
            cand = (x0, y0, x0 + bw, y0 + bh)
            if all(cand[0] > r[2] + 380 or cand[2] < r[0] - 380 or cand[1] > r[3] + 380 or cand[3] < r[1] - 380
                   for r in rects[4:] + boxes):
                boxes.append(cand)
        self.rects = rects + boxes
        self.convex, self.concave = [], []
        for (x0, y0, x1, y1) in self.rects:
            for px, py in ((x0, y0), (x0, y1), (x1, y0), (x1, y1)):
                (self.convex if (ox < px < ox + W and oy < py < oy + H) else self.concave).append((px, py))
        self.concave += [(ox, oy), (ox + W, oy), (ox, oy + H), (ox + W, oy + H)]
        # a start pose with clearance
        for _ in range(500):
            x, y = rng.uniform(ox + 250, ox + W - 250), rng.uniform(oy + 250, oy + H - 250)
            if all(not (r[0] - 250 < x < r[2] + 250 and r[1] - 250 < y < r[3] + 250) for r in self.rects):
                break
        self.start = (x, y, rng.randrange(4) * math.pi / 2 + math.radians(rng.uniform(-15.0, 15.0)))

    def ray(self, sx: float, sy: float, ang: float) -> tuple[float, float]:
        d, nrm = super().ray(sx, sy, ang)
        return d, nrm

    def truth_cells(self, cell: float = 100.0) -> tuple[set, set]:
        """(wall faces the robot can see, free cells it can reach) in world cells."""
        ox, oy, x1, y1 = self.room
        nx, ny = int((x1 - ox) / cell) + 4, int((y1 - oy) / cell) + 4
        occ = np.zeros((ny, nx), dtype=bool)
        for r in range(ny):
            for c in range(nx):
                x, y = ox - 2 * cell + (c + 0.5) * cell, oy - 2 * cell + (r + 0.5) * cell
                occ[r, c] = self.inside_wall(x, y) or not (ox <= x <= x1 and oy <= y <= y1)
        free = ~occ
        faces = occ & (_nbr_count(free) > 0)
        fs = {(r, c) for r, c in zip(*np.nonzero(faces))}
        fr = {(r, c) for r, c in zip(*np.nonzero(free))}
        return fs, fr


def simulate_general(seed: int, harsh: bool = False, max_s: float = 300.0, verbose: bool = False,
                     faults: Optional[list] = None, on_wall: bool = False) -> dict:
    cfg = Config()
    world = SimRoom(cfg, seed)
    if on_wall:                       # put down like the competition start: wall on the right
        rng = random.Random(seed)
        ox, oy, x1, _ = world.room
        world.start = (ox + rng.uniform(0.3, 0.6) * (x1 - ox), oy + 150.0 + rng.uniform(-10, 10),
                       math.radians(rng.uniform(-3, 3)))
    io = SimRobot(cfg, world, seed, harsh, start=world.start)
    if faults:
        io.faults = faults
    rep = run_general_mapping(io, cfg, max_s, dashboard=False, quiet=not verbose)
    ctl, mapper = rep["ctl"], rep["mapper"]
    x0, y0, _ = world.start
    faces, free = world.truth_cells()
    found, false_pos = set(), 0
    if ctl.P0_truth is not None:
        tx, ty, tth = ctl.P0_truth
        px, py = ctl.P0
        c, s_ = math.cos(tth), math.sin(tth)
        occ = mapper.freeze()
        ox, oy = world.room[0] - 200.0, world.room[1] - 200.0
        for (r, cc) in zip(*np.nonzero(occ)):
            mx, my = (cc + 0.5) * 100.0 - px, (r + 0.5) * 100.0 - py
            wx, wy = tx + mx * c - my * s_, ty + mx * s_ + my * c
            wc = (int(math.floor((wy - oy) / 100.0)), int(math.floor((wx - ox) / 100.0)))
            hit = {(wc[0] + a, wc[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1)} & faces
            if hit:
                found |= hit
            else:
                false_pos += 1
    # the faces a wall follower can see: everything the boundary + attached boxes show
    home = math.hypot(io.x - x0, io.y - y0)
    return {"seed": seed, "result": rep["result"], "time": rep["run_time_s"], "contacts": io.contacts,
            "wall_recall": round(len(found) / max(1, len(faces)), 2), "false_cells": false_pos,
            "closed": rep["boundary_closed"], "home_mm": round(home),
            "counts": rep["counts"], "rep": rep, "io": io, "world": world}


def run_general_self_test(n: int = 6, harsh: bool = False, seed0: int = 1) -> int:
    print(f"Option-2 self-test: {n} random rooms{' (harsh)' if harsh else ''}; odd rooms start next to a wall")
    bad = 0
    for i in range(n):
        r = simulate_general(seed0 + i, harsh, on_wall=(i % 2 == 1))
        ok = r["contacts"] == 0 and r["closed"] and r["false_cells"] <= 10 and r["home_mm"] <= 250
        bad += 0 if ok else 1
        idle = max([d for _, d in r["io"].idle_spans] + [0.0])
        print(f"  room {r['seed']:3d}: {r['result']:18s} round {'yes' if r['closed'] else 'NO '}  "
              f"walls found {r['wall_recall']:4.0%}  false {r['false_cells']:3d}  back {r['home_mm']:5d} mm  "
              f"contacts {r['contacts']}  {r['time']:5.1f} s  longest stop {idle:.1f} s"
              f"{'' if ok else '   <-- check'}")
    return 0 if bad == 0 else 1


# =============================================================================
# 12. MODES, MENU, SERVICE
# =============================================================================

def run_general_mapping(io, cfg: Config, max_s: float, room_mm: Optional[float] = None,
                        dashboard: bool = True, quiet: bool = False) -> dict:
    """Option 2: map any room by following its walls (straight lines and 90 deg
    turns only), then drive home along the robot's own track."""
    cfg = effective_config(io, cfg)
    room = float(room_mm or cfg.general_room_mm)
    gcfg = dc_replace(cfg, arena_mm=2.0 * room, run_limit_s=max_s)   # start in the middle of the grid
    est = PoseEstimator(gcfg, room, room, 0.0)
    sens = SensorBank()
    mapper = RoomMap(gcfg)
    tele = Telemetry("GENERAL MAPPING")
    server = start_dashboard(gcfg, tele) if dashboard else None
    med = wait_for_start(io, gcfg, sens, est, use_button=False) or {}
    enc_note = io.verify_encoders() if hasattr(io, "verify_encoders") else ""
    if enc_note and not quiet:
        print(enc_note)
    ctl = RoomController(gcfg, est, sens, mapper, io.now(), max_s)
    if enc_note:
        ctl._log(enc_note)
    if getattr(io, "is_sim", False):
        ctl.truth_fn = lambda: f"{io.x:5.0f},{io.y:5.0f},{math.degrees(io.th):6.1f}"
        ctl.truth_pose = lambda: (io.x, io.y, io.th)
    if not ctl.start_on_wall(io.now(), med.get("right")) and not quiet:
        print("No wall within 26 cm on the right: looking for the nearest wall first.")
    if not quiet:
        print(f"START general mapping (cruise {gcfg.cruise_mm_s:.0f} mm/s, up to {max_s:.0f} s)")
    t_run = run_controller(io, gcfg, est, sens, mapper, ctl, tele, button_stop=True, quiet=quiet)
    binary = mapper.final_map()
    report = {"version": VERSION, "label": "general", "result": ctl.result, "run_time_s": round(t_run, 1),
              "wall_cells": int(binary.sum()), "rays": mapper.rays, "counts": ctl.counts,
              "boundary_closed": ctl.closed, "log": ctl.log[-800:]}
    occupancy = mapper.final_occupancy()
    if not getattr(io, "is_sim", False):
        save_map_files(binary, report, prefix="general")
        write_png(OUT_DIR / "general_occupancy.png", render_map_rgb(occupancy, 1200, 1200))
        np.savetxt(OUT_DIR / "general_occupancy.csv", occupancy[::-1], fmt="%.3f", delimiter=",")
    if not quiet:
        print(f"\nGeneral mapping finished: {ctl.result}, {t_run:.0f} s, {int(binary.sum())} wall cells, "
              f"walls followed all round: {'yes' if ctl.closed else 'no'}")
    report["binary"], report["occupancy"] = binary, occupancy
    report["server"] = server
    report["mapper"], report["est"], report["ctl"] = mapper, est, ctl
    return report


def ask_mm(label: str, default: float, lo: float, hi: float) -> float:
    raw = input(f"{label} [{default:.0f}]: ").strip()
    try:
        v = float(raw) if raw else default
    except ValueError:
        v = default
    return v if lo <= v <= hi else default


def acquire_lock():
    try:
        import fcntl
        fh = open(LOCK_PATH, "w")
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fh
    except Exception:
        print("Another copy of this program is using the GPIO (is the 'terra' service running?).")
        print("Stop it first:  sudo systemctl stop terra")
        raise SystemExit(2)


def preflight_text(cfg: Config) -> None:
    print("\nPLACE THE ROBOT: centre mark on the X, facing along the start wall that is on its RIGHT")
    print("(that wall then becomes the bottom edge of the map; the start spot is bottom-left).")


def competition_service(cfg: Config) -> None:
    """Boot mode: wait for the button, run, freeze, show the map on HDMI.
    Hold the button for 3 s while the map is shown to arm a new run."""
    lock = acquire_lock()
    cal = load_calibration()
    while True:
        io = HardwareRobot(cfg, cal, cfg.gpio_backend)
        try:
            print(f"\nTERRA INCOGNITA {VERSION} - competition mode ({io.backend.name})")
            preflight_text(cfg)
            rep = run_competition(io, cfg, use_button=True, dashboard=False,
                                  status_cb=lambda v: print(f"\r  sensors F={v['front']} L={v['left']} "
                                                            f"R={v['right']}  - waiting for start button   ",
                                                            end="", flush=True))
            state = {"t": None}

            def hold() -> bool:
                if io.button_pressed():
                    state["t"] = state["t"] or time.monotonic()
                    return time.monotonic() - state["t"] < 3.0
                state["t"] = None
                return True
            show_map_on_screen(rep["binary"], hold=hold, window_ok=False)
            while io.button_pressed():
                time.sleep(0.05)
        finally:
            io.close()
    del lock


def show_last_map() -> None:
    path = OUT_DIR / "competition_map.csv"
    if not path.exists():
        print("No competition map saved yet.")
        return
    binary = load_map_csv(path)
    print(f"Showing the frozen map from {path.name} (unchanged). Ctrl+C to stop.")
    try:
        show_map_on_screen(binary, hold=lambda: True)
    except KeyboardInterrupt:
        pass


def install_service() -> None:
    if os.geteuid() != 0:
        raise SystemExit("Run with sudo, using the python that has numpy (e.g. the venv):  "
                         "sudo ~/terra/venv/bin/python terra_incognita.py --install-service")
    unit = f"""[Unit]
Description=Terra Incognita robot - competition mode (waits for the start button)
After=pigpiod.service
Wants=pigpiod.service
Conflicts=getty@tty1.service

[Service]
Type=simple
WorkingDirectory={HERE}
ExecStart={sys.executable} -u {Path(__file__).resolve()} --competition
StandardInput=tty
StandardOutput=tty
StandardError=tty
TTYPath=/dev/tty1
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
"""
    SERVICE_PATH.write_text(unit)
    os.system("systemctl daemon-reload && systemctl enable terra.service")
    print(f"Installed {SERVICE_PATH}.  It starts at every boot.")
    print("Start now: sudo systemctl start terra    Stop: sudo systemctl stop terra")
    print("Disable  : sudo systemctl disable terra")


def menu(cfg: Config, backend: str) -> None:
    lock = acquire_lock()
    while True:
        cfg = load_config()
        print("\n=====================================================")
        print(f" TERRA INCOGNITA  {VERSION}")
        print("=====================================================")
        print(" 1. Competition run   (start button, frozen map, HDMI display)")
        print(" 2. General-purpose mapping   (live browser map)")
        print(" 3. Practice lap      (ENTER to start, live browser map)")
        print(" 4. Calibration & checks")
        print(" 5. Show the last competition map")
        print(" 0. Exit")
        choice = input("Select: ").strip()
        try:
            if choice == "1" or choice == "3":
                cal = load_calibration()
                io = HardwareRobot(cfg, cal, backend)
                try:
                    print(f"GPIO backend: {io.backend.name}")
                    preflight_text(cfg)
                    if choice == "3":
                        input("ENTER to start the practice lap (Ctrl+C or the button stops it)...")
                    rep = run_competition(io, cfg, use_button=(choice == "1"), dashboard=(choice == "3"),
                                          label="competition" if choice == "1" else "practice")
                    if choice == "3" and rep["result"] == "HOME":
                        upd = {}
                        new_track = round(cfg.track_scale * rep.get("track_mult", 1.0), 4)
                        if abs(new_track - cfg.track_scale) > 0.01:
                            upd["track_scale"] = new_track
                        new_ratio = round(rep.get("wheel_ratio", cfg.wheel_ratio), 5)
                        if abs(new_ratio - cfg.wheel_ratio) > 0.001:
                            upd["wheel_ratio"] = new_ratio
                        new_wheel = round(cfg.wheel_diameter_mm * rep.get("odometry_scale", 1.0), 3)
                        if abs(new_wheel - cfg.wheel_diameter_mm) > 0.05:
                            upd["wheel_diameter_mm"] = new_wheel
                        if upd:
                            save_config_values(upd)
                            print(f"Learned on this floor and saved to terra_config.json: {upd}")
                finally:
                    io.close()
                try:
                    show_map_on_screen(rep["binary"], hold=None if os.environ.get("DISPLAY") else
                                       (lambda: True), window_ok=True)
                except KeyboardInterrupt:
                    pass
            elif choice == "2":
                cal = load_calibration()
                print("\nGENERAL MAPPING - straight lines and 90 degree turns only.")
                print("BEST: put the robot next to a wall, the wall on its RIGHT about 10-20 cm away,")
                print("pointing along it (like the competition start).  It follows all the walls round,")
                print("closes the loop and stops back where it started.")
                print("(Anywhere else: it first turns once to find the nearest wall and drives to it.)")
                room = cfg.general_room_mm
                max_s = ask_mm("Time limit s", 300, 20, 1800)
                input("ENTER to start (the button or Ctrl+C stops it)...")
                io = HardwareRobot(cfg, cal, backend)
                try:
                    print(f"GPIO backend: {io.backend.name}")
                    rep = run_general_mapping(io, cfg, max_s, room)
                finally:
                    io.close()
                ratio = round(rep["est"].ratio, 5)
                if rep["result"].startswith("RETURNED") and abs(ratio - cfg.wheel_ratio) > 0.001:
                    save_config_values({"wheel_ratio": ratio})
                    print(f"Learned wheel-size ratio {ratio} saved to terra_config.json")
                print(f"Occupancy map saved: {OUT_DIR / 'general_occupancy.png'}  (+ .csv); "
                      f"wall-only version: general_map.png")
                try:
                    show_map_on_screen(rep["occupancy"], hold=None if os.environ.get("DISPLAY") else
                                       (lambda: True), window_ok=True, png_name="general_occupancy.png")
                except KeyboardInterrupt:
                    pass
            elif choice == "4":
                calibration_menu(cfg)
            elif choice == "5":
                show_last_map()
            elif choice in ("0", "q", "exit"):
                break
        except KeyboardInterrupt:
            print("\n(cancelled)")
        except (FileNotFoundError, ValueError) as exc:
            print(f"\n{exc}")
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print(f"\nERROR: {exc}")
    del lock


def main() -> None:
    ap = argparse.ArgumentParser(description="Terra Incognita robot controller")
    ap.add_argument("--competition", action="store_true", help="boot mode: wait for start button, run, show map")
    ap.add_argument("--self-test", action="store_true", help="simulate random legal arenas (no hardware)")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--harsh", action="store_true", help="self-test with worse wheels and sensors")
    ap.add_argument("--general", action="store_true", help="self-test option 2 in random rooms")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--show-map", action="store_true", help="show the last frozen competition map")
    ap.add_argument("--install-service", action="store_true")
    ap.add_argument("--gpio", choices=("auto", "pigpio", "rpigpio"), default=None)
    args = ap.parse_args()
    if args.self_test:
        if args.general:
            raise SystemExit(run_general_self_test(args.runs, args.harsh, args.seed))
        raise SystemExit(run_self_test(args.runs, args.harsh, args.seed))
    if args.install_service:
        install_service()
        return
    if args.show_map:
        show_last_map()
        return
    cfg = load_config()
    if args.gpio:
        cfg.gpio_backend = args.gpio
    if args.competition:
        competition_service(cfg)
    else:
        menu(cfg, cfg.gpio_backend)


if __name__ == "__main__":
    main()
