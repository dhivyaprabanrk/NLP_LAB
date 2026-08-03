from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

documents = []
labels = []

n = int(input("Enter number of documents: "))

for i in range(n):
    document = input(f"Enter document {i + 1}: ")
    documents.append(document)

    category = input("Enter category: ")
    labels.append(category)

# Rule-Based Classification
rule_predictions = []

for document in documents:
    document = document.lower()

    if "contract" in document:
        rule_predictions.append("contract")
    elif "judgment" in document:
        rule_predictions.append("judgment")
    else:
        rule_predictions.append("agreement")

rule_accuracy = accuracy_score(labels, rule_predictions)

# Maximum Entropy (Logistic Regression)
vectorizer = CountVectorizer()

X = vectorizer.fit_transform(documents)

model = LogisticRegression(max_iter=1000)

model.fit(X, labels)

ml_predictions = model.predict(X)

ml_accuracy = accuracy_score(labels, ml_predictions)

print("\nRule-Based Accuracy:", rule_accuracy)
print("Maximum Entropy Accuracy:", ml_accuracy)