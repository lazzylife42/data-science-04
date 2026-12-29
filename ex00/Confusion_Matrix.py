import sys

import matplotlib
import matplotlib.pyplot as plt

from utils.utils import ROOT, load_labels


def confusion_matrix(truth, pred, labels):
	"""Rows = true label, columns = predicted label."""
	index = {label: i for i, label in enumerate(labels)}
	matrix = [[0] * len(labels) for _ in labels]
	for t, p in zip(truth, pred):
		matrix[index[t]][index[p]] += 1
	return matrix


def print_report(matrix, labels):
	n = len(labels)
	total = sum(sum(row) for row in matrix)
	print(f"{'':10}{'precision':>10}{'recall':>10}{'f1-score':>10}{'total':>10}")
	for i, label in enumerate(labels):
		tp = matrix[i][i]
		predicted = sum(matrix[r][i] for r in range(n))  # column sum
		actual = sum(matrix[i])  # row sum
		precision = tp / predicted if predicted else 0.0
		recall = tp / actual if actual else 0.0
		f1 = (
			2 * precision * recall / (precision + recall) if precision + recall else 0.0
		)
		print(f"{label:10}{precision:>10.2f}{recall:>10.2f}{f1:>10.2f}{actual:>10}")
	accuracy = sum(matrix[i][i] for i in range(n)) / total
	print()
	print(f"{'accuracy':10}{'':20}{accuracy:>10.2f}{total:>10}")
	print(
		"["
		+ "\n ".join("[" + " ".join(str(v) for v in row) + "]" for row in matrix)
		+ "]"
	)


def display(matrix, labels):
	fig, ax = plt.subplots(figsize=(20, 12))
	im = ax.imshow(matrix, cmap="viridis")
	fig.colorbar(im)
	ax.set_xticks(range(len(labels)), labels)
	ax.set_yticks(range(len(labels)), labels)
	for i, row in enumerate(matrix):
		for j, v in enumerate(row):
			ax.text(j, i, v, ha="center", va="center", color="white")

	if matplotlib.get_backend().lower() == "agg":
		fig.savefig("confusion_matrix.svg", dpi=200, bbox_inches="tight")
		print("Pas d'affichage : graphe sauvé dans confusion_matrix.svg")
	else:
		plt.show()


def main():
	if len(sys.argv) != 3:
		print(f"usage: {sys.argv[0]} predictions.txt truth.txt", file=sys.stderr)
		sys.exit(1)
	try:
		pred = load_labels(ROOT / sys.argv[1])
		truth = load_labels(ROOT / sys.argv[2])
	except OSError as e:
		print(f"Error: {e}", file=sys.stderr)
		sys.exit(1)
	if not truth:
		print("Error: files are empty", file=sys.stderr)
		sys.exit(1)
	if len(pred) != len(truth):
		print("Error: files have different lengths", file=sys.stderr)
		sys.exit(1)

	labels = sorted(set(truth) | set(pred))
	matrix = confusion_matrix(truth, pred, labels)
	print_report(matrix, labels)
	display(matrix, labels)


if __name__ == "__main__":
	main()
