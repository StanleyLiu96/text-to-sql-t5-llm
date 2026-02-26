import matplotlib.pyplot as plt

# Data
k_values = [0, 1, 2, 3]
f1_scores = [0.12, 0.11, 0.13, 0.15]

# Make the plot
plt.figure()
plt.plot(k_values, f1_scores, marker='o')
plt.xticks(k_values)
plt.xlabel('k')
plt.ylabel('Record F1')
plt.title('F1 Score on Dev Set for Different k Values')
plt.grid(True, alpha=0.5)
plt.tight_layout()

# Save the plot
plt.savefig('f1_vs_k.png', dpi=200)
