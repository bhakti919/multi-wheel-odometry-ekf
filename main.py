# main.py
"""
Multi-wheel odometry EKF demo (Python)
- Simulates 4 asynchronous wheel encoders (threads)
- Aggregates ticks per EKF interval (50 Hz)
- EKF estimates state [x, y, theta, v, omega]
- Outputs odometry at 50 Hz (JSON lines) and saves CSV logs:
    odom.csv    -> t,x,y,theta,v,omega
    wheel_raw.csv -> t,wl1,wl2,wr1,wr2
Run: python main.py
"""
import threading, queue, time, math, json, random, csv, os
from collections import deque
import numpy as np

# ---------------- CONFIG ----------------
WHEEL_RADIUS = 0.05         # m
TICKS_PER_REV = 500
WHEEL_BASE = 0.4            # distance between left & right wheels (m)
DT_EKF = 1.0 / 50.0         # 50 Hz
ENC_THREAD_BASE = 0.005     # base sleep for encoder threads (s)
SIM_DURATION = 30.0         # seconds
NOISE_STD_TICKS = 0.5
QUEUE_MAX = 2000

PROCESS_NOISE = np.diag([1e-4, 1e-4, 1e-5, 1e-2, 1e-3])  # Q
MEAS_NOISE_PER_WHEEL = 0.05

# conversions
TICK_TO_M = (2.0 * math.pi * WHEEL_RADIUS) / TICKS_PER_REV
def ticks_to_meters(ticks): return ticks * TICK_TO_M
def ticks_to_velocity(ticks, dt):
    if dt <= 0: return 0.0
    return ticks_to_meters(ticks) / dt

# ---------------- True robot sim ----------------
class TrueRobotSim:
    def __init__(self):
        self.x = 0.0; self.y = 0.0; self.theta = 0.0
        self.v = 0.4
        self.omega = 0.1
        self._start = time.time()
    def step(self, dt):
        self.x += self.v * math.cos(self.theta) * dt
        self.y += self.v * math.sin(self.theta) * dt
        self.theta += self.omega * dt
        t = time.time() - self._start
        self.omega = 0.1 + 0.05 * math.sin(0.1 * t)
    def wheel_vels(self):
        v_left = self.v - (self.omega * WHEEL_BASE / 2.0)
        v_right = self.v + (self.omega * WHEEL_BASE / 2.0)
        return [v_left, v_left, v_right, v_right]

# ---------------- Encoder producer thread ----------------
class EncoderProducer(threading.Thread):
    def __init__(self, wheel_id, q, sim, stop_event):
        super().__init__(daemon=True)
        self.wheel_id = wheel_id
        self.q = q
        self.sim = sim
        self.stop_event = stop_event
        self.rng = random.Random(1234 + wheel_id)
    def run(self):
        last = time.time()
        while not self.stop_event.is_set():
            now = time.time()
            dt = now - last
            if dt <= 0:
                dt = ENC_THREAD_BASE
            v = self.sim.wheel_vels()[self.wheel_id]
            ideal_ticks = v * dt / TICK_TO_M
            noisy = ideal_ticks + self.rng.gauss(0.0, NOISE_STD_TICKS)
            ticks = int(round(noisy))
            msg = {'t': now, 'wheel_id': self.wheel_id, 'ticks': ticks}
            try:
                self.q.put_nowait(msg)
            except queue.Full:
                # if queue full, drop (rare if queue large)
                pass
            # jitter sleep to simulate async behavior
            jitter = self.rng.uniform(0.0, ENC_THREAD_BASE * 2.0)
            time.sleep(max(0.0, ENC_THREAD_BASE + jitter))
            last = now

# ---------------- EKF ----------------
class EKFOdometry:
    def __init__(self, wheel_base, dt):
        # state: x,y,theta,v,omega
        self.x = np.zeros((5,1))
        self.P = np.eye(5) * 1e-3
        self.Q = PROCESS_NOISE
        self.R = np.eye(4) * (MEAS_NOISE_PER_WHEEL**2)
        self.b = wheel_base
        self.dt = dt
    def predict(self):
        theta = float(self.x[2,0])
        v = float(self.x[3,0])
        omega = float(self.x[4,0])
        dt = self.dt
        xpred = np.zeros((5,1))
        xpred[0,0] = self.x[0,0] + v * math.cos(theta) * dt
        xpred[1,0] = self.x[1,0] + v * math.sin(theta) * dt
        xpred[2,0] = self.x[2,0] + omega * dt
        xpred[3,0] = v
        xpred[4,0] = omega
        # Jacobian F
        F = np.eye(5)
        F[0,3] = math.cos(theta) * dt
        F[0,2] = -v * math.sin(theta) * dt
        F[1,3] = math.sin(theta) * dt
        F[1,2] = v * math.cos(theta) * dt
        F[2,4] = dt
        self.x = xpred
        self.P = F @ self.P @ F.T + self.Q
    def update(self, wheel_vels):
        H = np.zeros((4,5))
        H[0,3] = 1.0; H[0,4] = -self.b/2.0
        H[1,3] = 1.0; H[1,4] = -self.b/2.0
        H[2,3] = 1.0; H[2,4] = +self.b/2.0
        H[3,3] = 1.0; H[3,4] = +self.b/2.0
        z = np.array(wheel_vels).reshape((4,1))
        zpred = H @ self.x
        y = z - zpred
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(5)
        self.P = (I - K @ H) @ self.P
    def state(self):
        return [float(self.x[i,0]) for i in range(5)]

# ---------------- Estimator thread ----------------
class Estimator(threading.Thread):
    def __init__(self, q, stop_event):
        super().__init__(daemon=True)
        self.q = q
        self.stop_event = stop_event
        self.lock = threading.Lock()
        self.per_wheel_ticks = [0,0,0,0]
        self.ekf = EKFOdometry(WHEEL_BASE, DT_EKF)
        self.odom_file = open("odom.csv", "w", newline='')
        self.wheel_file = open("wheel_raw.csv", "w", newline='')
        self.odom_writer = csv.writer(self.odom_file)
        self.wheel_writer = csv.writer(self.wheel_file)
        self.odom_writer.writerow(["t","x","y","theta","v","omega"])
        self.wheel_writer.writerow(["t","wl1","wl2","wr1","wr2"])
    def run(self):
        next_update = time.time()
        start_time = next_update
        while not self.stop_event.is_set():
            # drain queue (non-blocking)
            try:
                while True:
                    msg = self.q.get_nowait()
                    wid = msg['wheel_id']; ticks = msg['ticks']
                    with self.lock:
                        self.per_wheel_ticks[wid] += ticks
                    self.q.task_done()
            except queue.Empty:
                pass
            now = time.time()
            if now >= next_update:
                # snapshot and reset counters
                with self.lock:
                    ticks_snapshot = self.per_wheel_ticks.copy()
                    self.per_wheel_ticks = [0,0,0,0]
                wheel_vels = [ticks_to_velocity(t, DT_EKF) for t in ticks_snapshot]
                self.ekf.dt = DT_EKF
                self.ekf.predict()
                self.ekf.update(wheel_vels)
                s = self.ekf.state()
                t_rel = now - start_time
                self.odom_writer.writerow([f"{t_rel:.6f}"] + [f"{v:.6f}" for v in s])
                self.wheel_writer.writerow([f"{t_rel:.6f}"] + [f"{v:.6f}" for v in wheel_vels])
                # print JSON line
                print(json.dumps({"t":t_rel, "x":s[0], "y":s[1], "theta":s[2], "v":s[3], "omega":s[4]}))
                next_update += DT_EKF
            else:
                time.sleep(0.001)
        self.odom_file.close()
        self.wheel_file.close()

# ---------------- Main ----------------
def main():
    q = queue.Queue(maxsize=QUEUE_MAX)
    stop_event = threading.Event()
    sim = TrueRobotSim()
    # start producers
    producers = []
    for i in range(4):
        p = EncoderProducer(i, q, sim, stop_event)
        p.start()
        producers.append(p)
    # start estimator
    est = Estimator(q, stop_event)
    est.start()
    # run sim
    t0 = time.time()
    try:
        while time.time() - t0 < SIM_DURATION:
            sim.step(0.01)
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("Interrupted by user.")
    stop_event.set()
    # wait small for threads to finish
    time.sleep(0.2)
    print("Simulation ended. CSV outputs: odom.csv, wheel_raw.csv")

if __name__ == "__main__":
    main()
