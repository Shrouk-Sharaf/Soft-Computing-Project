import numpy as np
import matplotlib.pyplot as plt
def triangle(x, a, b, c):
    # 0 at a, 1 at b, 0 at c, straight lines between, 0 outside [a, c]
    return np.interp(x, [a, b, c], [0, 1, 0], left=0, right=0)

p5, p50, p95 = 80, 117, 181
x = np.linspace(40, 250, 500)
plt.plot(x, triangle(x, p5 - (p50 - p5), p5, p50), label="low")
plt.plot(x, triangle(x, p5, p50, p95), label="medium")
plt.plot(x, triangle(x, p50, p95, p95 + (p95 - p50)), label="high")
plt.xlabel("Glucose"); plt.ylabel("membership degree"); plt.legend(); plt.show()