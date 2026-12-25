from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,ConfusionMatrixDisplay

iris = load_iris()
X,y = iris.data,iris.target

print("classes:",len(iris.target_names))
print("points:",X.shape[0])

plt.scatter(X[:,0],X[:,1],c=y)
plt.xlabel(iris.feature_names[0])
plt.ylabel(iris.feature_names[1])
plt.savefig("output/iris_scatter.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)


models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "k-NN":KNeighborsClassifier(n_neighbors=3),
    "Decision Tree":DecisionTreeClassifier(max_depth=3)
}       



for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"{name} accuracy: {accuracy:.2f}")

    disp = ConfusionMatrixDisplay.from_predictions(
        y_test,y_pred,
        display_labels=iris.target_names,
        cmap="Blues"
    )
    disp.ax_.set_title(f"{name} Confusion Matrix")
    plt.savefig(f"output/confusion_{name.replace(' ', '_')}.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()
