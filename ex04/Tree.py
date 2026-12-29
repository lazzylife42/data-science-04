import sys

import matplotlib
import matplotlib.pyplot as plt
from sklearn import tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from utils.utils import ROOT, load_dataset

TARGET = "knight"


def display(estimator, feature_names, class_names, filename):
	fig, ax = plt.subplots(figsize=(30, 16))
	tree.plot_tree(
		estimator,
		ax=ax,
		filled=True,
		fontsize=9,
		feature_names=list(feature_names),
		class_names=list(class_names),
	)
	if matplotlib.get_backend().lower() == "agg":
		fig.savefig(filename, bbox_inches="tight")
		print(f"Pas d'affichage : graphe sauvé dans {filename}")
	else:
		plt.show()
	plt.close(fig)


def evaluate(model, X, y):
	"""Return the macro f1-score of the model on a 20 % validation split."""
	X_train, X_val, y_train, y_val = train_test_split(
		X, y, test_size=0.2, stratify=y, random_state=42
	)
	model.fit(X_train, y_train)
	return f1_score(y_val, model.predict(X_val), average="macro")


def main():
	if len(sys.argv) != 3:
		print(f"usage: {sys.argv[0]} Train_knight.csv Test_knight.csv",
			  file=sys.stderr)
		sys.exit(1)
	try:
		df_train = load_dataset(ROOT / sys.argv[1])
		df_test = load_dataset(ROOT / sys.argv[2])
	except OSError as e:
		print(f"Error: {e}", file=sys.stderr)
		sys.exit(1)

	X = df_train.drop(columns=TARGET)
	y = df_train[TARGET]
	models = {
		"forest": RandomForestClassifier(n_estimators=100, random_state=42),
		"tree": tree.DecisionTreeClassifier(random_state=42),
	}

	scores = {name: evaluate(model, X, y) for name, model in models.items()}
	for name, score in scores.items():
		print(f"{name} f1 validation : {score:.3f}")

	best = max(scores, key=scores.get)
	print(f"Modèle retenu : {best}")
	model = models[best].fit(X, y)

	with open("Tree.txt", "w") as f:
		f.write("\n".join(model.predict(df_test)) + "\n")

	estimator = model.estimators_[0] if best == "forest" else model
	display(estimator, X.columns, model.classes_, f"{best}.svg")


if __name__ == "__main__":
	main()