import numpy as np

# Confusion matrix from your latest test evaluation
cm = np.array([
    [541, 102, 9, 30, 17, 0],
    [245, 165, 26, 34, 24, 0],
    [225, 212, 51, 100, 100, 0],
    [70, 31, 7, 32, 44, 0],
    [33, 23, 22, 74, 282, 4],
    [0, 0, 0, 0, 0, 0]
])

categories = ["D", "DD", "CS", "SCS", "VSCS", "SUCS"]

print("\nDETAILED MODEL EVALUATION\n")

precisions = []
recalls = []
f1_scores = []

for i, category in enumerate(categories):

    tp = cm[i, i]
    actual = cm[i, :].sum()
    predicted = cm[:, i].sum()

    precision = tp / predicted if predicted > 0 else 0
    recall = tp / actual if actual > 0 else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    if actual == 0:
        print(f"{category}: No test images available")
        continue

    precisions.append(precision)
    recalls.append(recall)
    f1_scores.append(f1)

    print(f"\nCategory: {category}")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")
    print(f"F1 Score: {f1 * 100:.2f}%")

print("\nOVERALL MACRO METRICS")
print(f"Precision: {np.mean(precisions) * 100:.2f}%")
print(f"Recall: {np.mean(recalls) * 100:.2f}%")
print(f"F1 Score: {np.mean(f1_scores) * 100:.2f}%")