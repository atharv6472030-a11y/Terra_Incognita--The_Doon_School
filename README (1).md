# Terra Incognita – Autonomous Mapping Robot

Entry for **Terra Incognita, IPSC IT Fest 2026**.

A small two-wheeled robot explores an unknown 3 m × 3 m arena on its own, builds a map of the walls and obstacles, returns to its starting point, and shows the finished map on an HDMI screen. All the computation happens on the robot's Raspberry Pi 4. No laptop, network or LIDAR is used during a run.

---

## Hardware

| Part | Details |
|---|---|
| Computer | Raspberry Pi 4 |
| Motors | 2 × CHN203 DC gear motors with built-in quadrature encoders |
| Motor driver | TB6612FNG |
| Distance sensors | 3 × HC-SR04 ultrasonic sensors (front, left, right) |
| Start switch | Push button or toggle switch between GPIO7 and GND |
| Size | About 110 × 110 mm |

### Wiring (BCM GPIO numbers)

| Signal | GPIO | Physical pin |
|---|---|---|
| Left motor PWM / IN1 / IN2 | 12 / 5 / 6 | 32 / 29 / 31 |
| Right motor PWM / IN1 / IN2 | 13 / 16 / 20 | 33 / 36 / 38 |
| Motor driver STBY | 21 | 40 |
| Left encoder A / B | 19 / 26 | 35 / 37 |
| Right encoder A / B | 4 / 25 | 7 / 22 |
| Front sonar TRIG / ECHO | 23 / 18 | 16 / 12 |
| Side sonars TRIG / ECHO | 17/27 and 22/24 | 11/13 and 15/18 |
| Start switch | 7 | 26 (other side to GND, pin 25) |

Each sonar ECHO line passes through a voltage divider so the Pi sees no more than 3.3 V.

---

## How it works

**Localisation.** The robot tracks its position from wheel-encoder odometry. It corrects that estimate against the walls it follows: the side sonar fixes its distance from the wall and its heading, and the front sonar fixes its position along the wall. It also learns wheel size, wheel imbalance and turning slip as it drives.

**Mapping.** Every sonar reading is stored with the robot's position at that moment. No single reading is trusted on its own. A wall is placed only where several consecutive echoes agree on a straight face, and that face is snapped to the 100 mm grid. An obstacle is accepted only if it has enough evidence, sits at a position the arena rules allow, and was never seen as free space or driven through.

**Navigation.** The robot follows the wall on its right for one complete lap of the arena, then drives back to the start X. A safety layer checks every motor command against the sonars, so the robot slows down and keeps clear of walls. If it stops making progress, it backs off and tries a different move rather than pushing into the wall.

**Motor control.** Each wheel's speed is controlled using its encoder. Acceleration is limited for smooth motion, and very small commands are raised to a minimum the motors can actually execute.

**Start check.** When the start switch is released, the robot makes a short wiggle on the X (about 1.5 s) to confirm which encoder belongs to which wheel. It corrects the calibration if needed, then starts.

**Map output.** When the run ends, the map is frozen and drawn full screen on HDMI as a 30 × 30 grid with wall cells filled and the start at the bottom-left. It is also saved as a PNG and a CSV.

---

## Setup

```bash
sudo apt update
sudo apt install -y pigpio-tools python3-pigpio python3-numpy python3-matplotlib python3-rpi.gpio
python3 -m venv --system-site-packages venv
source venv/bin/activate
```

Start the pigpio daemon (it must be running):

```bash
sudo systemctl enable --now pigpiod
```

Check the logic in the simulator. The motors don't move during this check:

```bash
python terra_incognita.py --self-test --runs 3
```

---

## Usage

```bash
python terra_incognita.py
```

| Menu option | Purpose |
|---|---|
| 1 | Competition run (waits for the start switch, then shows the map on HDMI) |
| 2 | General-purpose mapping of any room |
| 3 | Practice lap with a live map at `http://<pi-ip>:8765` |
| 4 | Calibration and checks |
| 5 | Show the last competition map |

### Calibration (menu 4, do once)

1. `a` – Encoders and motor directions (wheels raised)
2. `b` – Motor speed curves (wheels raised)
3. `c` – Sensor, encoder and switch check
4. `e` – Minimum motor command (on the floor)
5. `d` – Floor test: drive 1 m straight and turn 360°, then enter the measured results

### Competition mode at boot

```bash
sudo venv/bin/python terra_incognita.py --install-service
```

The robot now starts in competition mode whenever it powers on.

1. Place the robot's centre mark on the start X, with the wall on its right.
2. When told to start, press and release the start switch (or flip a toggle switch on, then off).
3. The robot maps the arena and stops back on the X.
4. The map appears on the HDMI screen.

---

## Files

| File | Purpose |
|---|---|
| `terra_incognita.py` | The complete robot program |
| `motor_test.py` | Stand-alone motor and encoder test |
| `README.md` | This file |

Created during the run: `motor_calibration.json` (calibration) and `maps/` (saved maps and run logs).
