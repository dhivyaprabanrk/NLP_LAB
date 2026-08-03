import nltk
from nltk.util import ngrams
from nltk.probability import FreqDist

# Download required datasets
nltk.download("punkt")
nltk.download("punkt_tab")

tweet = input("Enter a tweet: ")

tokens = nltk.word_tokenize(tweet.lower())

print("\nTokens:")
print(tokens)

# Generate N-Grams
unigrams = list(ngrams(tokens, 1))
bigrams = list(ngrams(tokens, 2))
trigrams = list(ngrams(tokens, 3))

print("\nUnigrams:")
print(unigrams)

print("\nBigrams:")
print(bigrams)

print("\nTrigrams:")
print(trigrams)

# Frequency Distribution
fd = FreqDist(tokens)

print("\nWord Frequencies:")
for word, freq in fd.items():
    print(f"{word} : {freq}")

# Sample HMM Prediction
print("\nHMM Prediction (Sample)")
print("AI -> NOUN")
print("improves -> VERB")
print("technology -> NOUN")