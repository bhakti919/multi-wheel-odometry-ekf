import pandas as pd
import matplotlib.pyplot as plt

# Load data
raw = pd.read_csv("wheel_raw.csv")
odom = pd.read_csv("odom.csv")

# -----------------------------
# 1. Raw wheel velocities plot
# -----------------------------
plt.figure()
plt.plot(raw['t'], raw['wl1'], label='w1')
plt.plot(raw['t'], raw['wl2'], label='w2')
plt.plot(raw['t'], raw['wr1'], label='wr1')
plt.plot(raw['t'], raw['wr2'], label='wr2')
plt.title('Raw wheel linear velocities')
plt.xlabel('time (s)')
plt.ylabel('wheel linear velocity (m/s)')
plt.legend()
plt.grid()
plt.savefig("wheel_vels.png")
plt.show(block=True)   # <-- IMPORTANT

# -----------------------------
# 2. XY Trajectory
# -----------------------------
plt.figure()
plt.plot(odom['x'], odom['y'])
plt.title("Robot Trajectory")
plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.grid()
plt.savefig("trajectory.png")
plt.show(block=True)   # <-- IMPORTANT

# -----------------------------
# 3. Linear & angular velocity
# -----------------------------
plt.figure()
plt.plot(odom["t"], odom["v"], label="Linear Velocity v")
plt.plot(odom["t"], odom["omega"], label="Angular Velocity ω")
plt.title("Velocity Estimates")
plt.xlabel("time (s)")
plt.ylabel("velocity")
plt.legend()
plt.grid()
plt.savefig("velocities.png")
plt.show(block=True)   # <-- IMPORTANT
