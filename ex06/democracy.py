import sys

from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion

from utils.utils import ROOT, load_dataset


def build_model():
	"""Soft vote: the class with the highest average probability wins."""
	return VotingClassifier(
		estimators=[
			("forest", RandomForestClassifier(n_estimators=100, random_state=42)),
			(
				"knn",
				make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=11)),
			),
			("tabpfn", TabPFNClassifier.create_default_for_version(ModelVersion.V2)),
		],
		voting="soft",
	)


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

	X, y = df_train.drop(columns="knight"), df_train["knight"]
	X_train, X_val, y_train, y_val = train_test_split(
		X, y, test_size=0.2, stratify=y, random_state=42
	)
	model = build_model()
	model.fit(X_train, y_train)
	score = f1_score(y_val, model.predict(X_val), average="macro")
	print(f"f1 validation : {score:.3f}")

	with open("Voting.txt", "w") as f:
		f.write("\n".join(model.predict(df_test)) + "\n")


if __name__ == "__main__":
	main()
