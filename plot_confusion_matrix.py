import matplotlib.pyplot as plt

# Dual-Head Pure-Python TF-IDF Ensemble metrics (n = 9,215)
tp, fp, fn, tn = 4089, 369, 450, 4307
total = tp + fp + fn + tn

acc = (tp + tn) / total
prec = tp / (tp + fp)
rec = tp / (tp + fn)
f1 = 2 * prec * rec / (prec + rec)

cm = [[tn, fp],
      [fn, tp]]

row_totals = [sum(row) for row in cm]
labels = [
    [f"TN\n{tn:,}\n({tn / row_totals[0] * 100:.1f}%)",
     f"FP\n{fp:,}\n({fp / row_totals[0] * 100:.1f}%)"],
    [f"FN\n{fn:,}\n({fn / row_totals[1] * 100:.1f}%)",
     f"TP\n{tp:,}\n({tp / row_totals[1] * 100:.1f}%)"],
]

fig, ax = plt.subplots(figsize=(7.5, 6), dpi=200)
fig.patch.set_facecolor("#0f172a")
ax.set_facecolor("#0f172a")

im = ax.imshow(cm, cmap="Blues", aspect="auto")

# Text annotations inside each cell
max_val = max(tp, fp, fn, tn)
for i in range(2):
    for j in range(2):
        val = cm[i][j]
        text_color = "white" if val > max_val * 0.45 else "#e2e8f0"
        ax.text(
            j, i, labels[i][j],
            ha="center", va="center",
            color=text_color, fontsize=14, fontweight="bold"
        )

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Genuine (0)", "Fake (1)"], color="#e2e8f0", fontsize=11)
ax.set_yticklabels(["Genuine (0)", "Fake (1)"], color="#e2e8f0", fontsize=11)

ax.set_xlabel("Predicted Label", color="#cbd5e1", fontsize=12, fontweight="bold", labelpad=10)
ax.set_ylabel("Actual Label", color="#cbd5e1", fontsize=12, fontweight="bold", labelpad=10)
ax.set_title(
    "Updated Confusion Matrix — Dual-Head TF-IDF Ensemble\n"
    f"Overall Accuracy: {acc*100:.2f}%  |  Precision: {prec*100:.2f}%  |  "
    f"Recall: {rec*100:.2f}%  |  F1: {f1*100:.2f}%",
    color="#f8fafc", fontsize=12, fontweight="bold", pad=16
)

# Subtle grid borders between cells
ax.set_xticks([0.5], minor=True)
ax.set_yticks([0.5], minor=True)
ax.grid(which="minor", color="#0f172a", linestyle="-", linewidth=3)
ax.tick_params(which="minor", bottom=False, left=False)
for spine in ax.spines.values():
    spine.set_visible(False)

cbar = plt.colorbar(im, ax=ax)
cbar.ax.yaxis.set_tick_params(color="#e2e8f0", labelcolor="#cbd5e1")
cbar.outline.set_edgecolor("#334155")

fig.text(
    0.5, 0.015,
    f"Combined Test Set (n = {total:,})  •  Kaggle Acc: 95.98% (n=6,065)  •  Amazon Acc: 81.75% (n=3,150)",
    ha="center", color="#94a3b8", fontsize=9.5
)

plt.tight_layout(rect=[0, 0.04, 1, 1])
plt.savefig("updated_confusion_matrix.png", dpi=200, facecolor="#0f172a")
print("Saved updated_confusion_matrix.png")
plt.show()