import math
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional

# ----------------------------
# Vector helpers (no numpy)
# ----------------------------
def v_add(a, b): return (a[0]+b[0], a[1]+b[1], a[2]+b[2])
def v_sub(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
def v_mul(a, s): return (a[0]*s, a[1]*s, a[2]*s)
def v_dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def v_len(a): return math.sqrt(v_dot(a, a))
def v_norm(a):
    L = v_len(a)
    if L < 1e-12:
        return (0.0, 0.0, 0.0)
    return (a[0]/L, a[1]/L, a[2]/L)

def clamp(x, lo, hi): return max(lo, min(hi, x))

# ----------------------------
# Data structures
# ----------------------------
@dataclass
class Sensor:
    id: int
    theta: float  # radians around cylinder
    z: float      # meters along vertical axis (0 = top of cover, H = bottom)
    pos_local: Tuple[float, float, float]  # local-to-bag coordinates

@dataclass
class HitReport:
    t: float
    sensor_id: int
    power_w: float
    speed_mps: float
    force_n: float
    angle_deg: float
    direction_azimuth_deg: float
    punch_dir: Tuple[float, float, float]
    hit_point_local: Tuple[float, float, float]
    impulse_ns: float

# ----------------------------
# Punching bag simulation
# ----------------------------
class PunchingBagSim:
    """
    Bag as a damped spherical pendulum.
    Anchor at origin (0,0,0). Bag position constrained to |r| = L.
    Cylinder cover attached to bag, with local coords centered at bag center.
    """
    def __init__(self,
                 mass_kg: float = 40.0,
                 rope_length_m: float = 1.2,
                 gravity: float = 9.81,
                 damping: float = 0.35,
                 cover_radius_m: float = 0.18,
                 cover_height_m: float = 0.9,
                 sensors_circ: int = 12,
                 sensors_vertical: int = 5):
        self.m = mass_kg
        self.L = rope_length_m
        self.g = gravity
        self.damping = damping

        # Bag state (start slightly displaced so it can swing)
        self.r = (0.15, -self.L * math.sqrt(max(0.0, 1 - (0.15/self.L)**2)), 0.0)  # (x, y, z); y down-ish
        # We'll use y as vertical axis pointing DOWN to keep signs simple.
        self.v = (0.0, 0.0, 0.0)

        # Cover geometry (cylinder around local Y axis)
        self.R = cover_radius_m
        self.H = cover_height_m

        # Sensors
        self.sensors = self._build_sensors(sensors_circ, sensors_vertical)

        # A simple "effective mass" for fist estimation (can tune)
        self.effective_fist_mass = 3.0  # kg

    def _build_sensors(self, n_circ: int, n_vert: int) -> List[Sensor]:
        sensors = []
        sid = 0
        for j in range(n_vert):
            # z along cylinder local Y-axis (down)
            z = (j + 0.5) * (self.H / n_vert)  # [0..H]
            for i in range(n_circ):
                theta = (2 * math.pi) * (i / n_circ)
                # local coordinates: cylinder around Y axis:
                # x = R cos(theta), z = R sin(theta), y = z_down
                x = self.R * math.cos(theta)
                y = z
                zc = self.R * math.sin(theta)
                sensors.append(Sensor(id=sid, theta=theta, z=z, pos_local=(x, y, zc)))
                sid += 1
        return sensors

    def step(self, dt: float):
        """
        Semi-implicit update:
        - compute tangential acceleration from gravity projected onto tangent plane
        - apply damping in tangent plane
        - update velocity and position
        - re-project to sphere constraint
        """
        r = self.r
        v = self.v
        L = self.L

        # Unit vector along rope (from anchor to bag)
        u = v_norm(r)

        # Gravity points "down" along +Y (since we chose y-down)
        g_vec = (0.0, self.g, 0.0)

        # Tangent component of gravity: g_tan = g - (g·u)u
        g_dot_u = v_dot(g_vec, u)
        g_tan = v_sub(g_vec, v_mul(u, g_dot_u))

        # Damping (only tangent)
        v_rad = v_mul(u, v_dot(v, u))
        v_tan = v_sub(v, v_rad)
        a_damp = v_mul(v_tan, -self.damping)

        # Total acceleration tangent
        a = v_add(g_tan, a_damp)

        # Semi-implicit: v <- v + a dt, r <- r + v dt
        v = v_add(v, v_mul(a, dt))
        r = v_add(r, v_mul(v, dt))

        # Re-project to constraint sphere
        u2 = v_norm(r)
        r = v_mul(u2, L)

        # Remove radial velocity drift (keep velocity tangent)
        v = v_sub(v, v_mul(u2, v_dot(v, u2)))

        self.r = r
        self.v = v

    def _closest_sensor(self, hit_local: Tuple[float, float, float]) -> Sensor:
        best = None
        best_d = 1e9
        for s in self.sensors:
            d = v_len(v_sub(hit_local, s.pos_local))
            if d < best_d:
                best_d = d
                best = s
        return best

    def punch(self,
              t: float,
              hit_theta: float,
              hit_y: float,
              punch_dir_world: Tuple[float, float, float],
              impulse_ns: float,
              contact_time_s: float = 0.02) -> HitReport:
        """
        Apply an impulse to the bag and compute sensor readouts.

        hit_theta: angle around cylinder in radians (0 on +X, pi/2 on +Z)
        hit_y: local down-axis position along cover [0..H]
        punch_dir_world: direction the fist is traveling (world)
        impulse_ns: magnitude of impulse J = ∫F dt (N*s)
        contact_time_s: assumed contact duration
        """
        # Build hit point in bag-local coordinates
        hit_y = clamp(hit_y, 0.0, self.H)
        hx = self.R * math.cos(hit_theta)
        hz = self.R * math.sin(hit_theta)
        hit_local = (hx, hit_y, hz)

        # Surface outward normal in bag-local (radially outward)
        normal_local = v_norm((hx, 0.0, hz))

        # For this simplified sim, assume bag-local axes align with world axes.
        # (In a game engine you would rotate local->world by bag orientation.)
        normal_world = normal_local

        punch_dir_world_n = v_norm(punch_dir_world)

        # Impulse vector
        J_vec = v_mul(punch_dir_world_n, impulse_ns)

        # Apply to bag velocity (impulse on COM)
        dv = v_mul(J_vec, 1.0 / self.m)
        self.v = v_add(self.v, dv)

        # Sensor selection
        sensor = self._closest_sensor(hit_local)

        # Estimate average force during contact: F_avg = J / dt
        force_n = impulse_ns / max(1e-6, contact_time_s)

        # Estimate fist speed from impulse: J ≈ m_eff * v_fist  => v_fist ≈ J / m_eff
        speed_mps = impulse_ns / self.effective_fist_mass

        # Estimate power: P ≈ F_avg * v_fist (watts)
        power_w = force_n * speed_mps

        # Angle: angle between punch direction and outward normal (0 = straight-on)
        cosang = clamp(v_dot(punch_dir_world_n, normal_world), -1.0, 1.0)
        angle_deg = math.degrees(math.acos(cosang))

        # Direction around bag (azimuth)
        direction_azimuth_deg = (math.degrees(math.atan2(punch_dir_world_n[2], punch_dir_world_n[0])) + 360) % 360

        return HitReport(
            t=t,
            sensor_id=sensor.id,
            power_w=power_w,
            speed_mps=speed_mps,
            force_n=force_n,
            angle_deg=angle_deg,
            direction_azimuth_deg=direction_azimuth_deg,
            punch_dir=punch_dir_world_n,
            hit_point_local=hit_local,
            impulse_ns=impulse_ns
        )

# ----------------------------
# Demo run
# ----------------------------
if __name__ == "__main__":
    sim = PunchingBagSim()

    dt = 1.0 / 240.0
    T = 6.0

    # Schedule a few random punches
    punches = [
        (1.0, 0.0, 0.35, (1.0, 0.0, 0.2), 120.0),
        (2.2, math.pi * 0.6, 0.55, (0.2, 0.0, -1.0), 160.0),
        (3.5, math.pi * 1.3, 0.25, (-1.0, 0.0, 0.1), 90.0),
        (4.8, math.pi * 0.2, 0.75, (0.7, 0.0, 0.7), 140.0),
    ]

    punch_index = 0
    reports: List[HitReport] = []

    t = 0.0
    while t < T + 1e-9:
        # Trigger punches
        if punch_index < len(punches):
            t0, theta, y, d, J = punches[punch_index]
            if t >= t0:
                rep = sim.punch(t=t, hit_theta=theta, hit_y=y, punch_dir_world=d, impulse_ns=J, contact_time_s=0.02)
                reports.append(rep)
                punch_index += 1

        # Step physics
        sim.step(dt)
        t += dt

    # Print punch reports
    for r in reports:
        print("\n--- Punch detected ---")
        print(f"time: {r.t:.3f}s | sensor: {r.sensor_id}")
        print(f"impulse: {r.impulse_ns:.1f} N*s")
        print(f"force(avg): {r.force_n:.0f} N")
        print(f"speed(est): {r.speed_mps:.2f} m/s")
        print(f"power(est): {r.power_w:.0f} W")
        print(f"angle vs normal: {r.angle_deg:.1f}°")
        print(f"direction azimuth: {r.direction_azimuth_deg:.1f}°")
        print(f"hit local point: {tuple(round(x, 3) for x in r.hit_point_local)}")
        print(f"punch dir: {tuple(round(x, 3) for x in r.punch_dir)}")

    # Final bag state
    print("\nFinal bag position (m):", tuple(round(x, 3) for x in sim.r))
    print("Final bag velocity (m/s):", tuple(round(x, 3) for x in sim.v))
