
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Load the original dataset
df = pd.read_csv("data/linear.csv")

x1 = np.linspace(-2, 2, 200)
x2 = 0.6 * x1 + 0.2

plt.figure(figsize=(7, 6))

plt.scatter(
    df[df["label"] == 0]["feature_1"],
    df[df["label"] == 0]["feature_2"],
    label="Class 0",
    alpha=0.6
)

plt.scatter(
    df[df["label"] == 1]["feature_1"],
    df[df["label"] == 1]["feature_2"],
    label="Class 1",
    alpha=0.6
)

plt.plot(
    x1, x2,
    "k--",
    linewidth=2,
    label="True boundary: x2 = 0.6x1 + 0.2"
)

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Verification of the Linear Dataset Boundary")
plt.legend()
plt.grid(alpha=0.2)
plt.show()
