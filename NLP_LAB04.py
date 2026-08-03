import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

documents = []

n = int(input("Enter number of documents: "))

for i in range(n):
    document = input(f"Enter document {i + 1}: ")
    documents.append(document)

query = input("\nEnter search query: ")

# TF-IDF
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(documents)

query_vector = vectorizer.transform([query])

scores = cosine_similarity(query_vector, X)

print("\nTF-IDF Similarity Scores:")
for i, score in enumerate(scores[0]):
    print(f"Document {i + 1}: {round(score, 3)}")

# LSA
svd = TruncatedSVD(n_components=2)

X_lsa = svd.fit_transform(X)
query_lsa = svd.transform(query_vector)

lsa_scores = cosine_similarity(query_lsa, X_lsa)

print("\nLSA Similarity Scores:")
for i, score in enumerate(lsa_scores[0]):
    print(f"Document {i + 1}: {round(score, 3)}")

best_document = np.argmax(lsa_scores)

print("\nMost Relevant Document:")
print(documents[best_document])