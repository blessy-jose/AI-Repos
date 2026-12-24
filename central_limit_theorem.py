
# The Central Limit Theorem (CLT) states that if we take a large number of independent random samples from any population 
# (regardless of its original distribution) and compute their sample means (averages), then the distribution of these means 
# will approximate a normal (bell-shaped) distribution, as long as the sample size is sufficiently large.


#When we perform a large number of independent random experiments and plot the probability distribution of outcomes, 
# the resulting distribution often approximates a normal (bell-shaped) curve. This happens because probabilities of 
# different outcomes follow structured patterns, and when we aggregate many trials, the shape naturally emerges due 
# to the underlying statistical properties of the system.

# Code to Simulate 10 Coin Flips & Plot Probability Curve

import numpy as np
import matplotlib.pyplot as plt

# Number of coin flips per experiment
n = 10

# Number of times we repeat the experiment (higher = smoother curve)
num_experiments = 10000

# Simulating the experiment
results = []
for _ in range(num_experiments):
    flips = np.random.choice([0, 1], size=n, p=[0.5, 0.5])  # 0 = Tails, 1 = Heads
    num_heads = np.sum(flips)  # Count the number of heads
    results.append(num_heads)

print("Simulated Results:")
print(results)

# Count occurrences of each possible number of heads (0 to 10)
values, counts = np.unique(results, return_counts=True)

# Convert counts to probabilities
probabilities = counts / num_experiments

# Plotting
plt.figure(figsize=(8, 5))
plt.bar(values, probabilities, color='lightcoral', edgecolor='black', alpha=0.7, label="Simulated Probabilities")
plt.plot(values, probabilities, 'o-', color='blue', label="Smooth Curve")  # Connecting dots for smoothness

# Labels and Title
plt.xlabel("Number of Heads in 10 Coin Flips")
plt.ylabel("Probability")
plt.title("Simulated Probability Distribution of Getting Heads in 10 Coin Flips")
plt.xticks(np.arange(0, n+1, 1))
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Show Plot
plt.show()
