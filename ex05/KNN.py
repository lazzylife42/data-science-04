import sys

import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils.utils import ROOT, load_dataset

TARGET = "knight"
ITERATIONS = 30


def display(results, filename):
	fig, _ax = plt.subplots(figsize=(15, 8))
	accuracies = [accuracy for accuracy, _f1 in results.values()]
	plt.plot(list(results.keys()), accuracies)
	plt.xlabel("k values")
	plt.ylabel("accuracy")
	if matplotlib.get_backend().lower() == "agg":
		fig.savefig(filename, bbox_inches="tight")
		print(f"Pas d'affichage : graphe sauvé dans {filename}")
	else:
		plt.show()
	plt.close(fig)


def compute_KNN(n_neighbors, X_train, X_val, y_train, y_val):
	model = make_pipeline(
		StandardScaler(), KNeighborsClassifier(n_neighbors=n_neighbors)
	)
	model.fit(X_train, y_train)
	pred = model.predict(X_val)
	return accuracy_score(y_val, pred), f1_score(y_val, pred, average="macro")


def main():
	if len(sys.argv) != 3:
		print(f"usage: {sys.argv[0]} Train_knight.csv Test_knight.csv", file=sys.stderr)
		sys.exit(1)
	try:
		df_train = load_dataset(ROOT / sys.argv[1])
		df_test = load_dataset(ROOT / sys.argv[2])
	except OSError as e:
		print(f"Error: {e}", file=sys.stderr)
		sys.exit(1)

	X = df_train.drop(columns=TARGET)
	y = df_train[TARGET]
	X_train, X_val, y_train, y_val = train_test_split(
		X, y, test_size=0.2, stratify=y, random_state=42
	)
	results = {}
	for i in range(1, ITERATIONS + 1):
		print(f"Iteration {i} in {ITERATIONS}")
		results[i] = compute_KNN(
			n_neighbors=i, X_train=X_train, X_val=X_val, y_train=y_train, y_val=y_val
		)

	display(results, filename="KNN.svg")
	best_k = max(results, key=results.get)
	accuracy, f1 = results[best_k]
	print(f"Meilleur k={best_k} : accuracy {accuracy:.3f}, f1 {f1:.3f}")

	model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best_k))
	model.fit(X, y)

	with open("KNN.txt", "w") as f:
		f.write("\n".join(model.predict(df_test)) + "\n")


if __name__ == "__main__":
	main()
