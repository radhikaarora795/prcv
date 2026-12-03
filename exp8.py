import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

iris = load_iris()

X_train, X_test, y_train, y_test = train_test_split(
    iris.data,
    iris.target,
    test_size=0.3,
    random_state=42,
    stratify=iris.target
)

scaler = StandardScaler().fit(X_train)
X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)

# ---- KNN: Try K = 1..15 ----
ks = range(1, 16)
accs = []

for k in ks:
    knn = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
    accs.append(accuracy_score(y_test, knn.predict(X_test)))

best_k = ks[int(np.argmax(accs))]

print('Best K =', best_k, '| accuracy =', max(accs))

knn = KNeighborsClassifier(n_neighbors=best_k).fit(X_train, y_train)
knn_pred = knn.predict(X_test)

# ---- SVM (RBF) ----
svm = SVC(kernel='rbf', C=1.0, gamma='scale').fit(X_train, y_train)
svm_pred = svm.predict(X_test)

for name, pred in [('KNN', knn_pred), ('SVM', svm_pred)]:
    print(f'\n===== {name} =====')
    print('Accuracy:', accuracy_score(y_test, pred))
    print('Confusion matrix:\n', confusion_matrix(y_test, pred))
    print(
        classification_report(
            y_test,
            pred,
            target_names=iris.target_names
        )
    )

plt.plot(list(ks), accs, marker='o')
plt.xlabel('K')
plt.ylabel('Test accuracy')
plt.title('KNN: Accuracy vs K')
plt.grid(True)
plt.show()