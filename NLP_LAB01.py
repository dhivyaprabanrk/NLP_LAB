import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Download necessary NLTK data (if not already downloaded)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')
try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    nltk.download('omw-1.4')
try:
    nltk.data.find('tokenizers/punkt_tab') # Add punkt_tab download
except LookupError:
    nltk.download('punkt_tab')

print("NLTK libraries and data loaded successfully!")

sample_text = "I am running, jumping, and playing. These activities are very enjoyable. The quick brown foxes are running quickly."
print(f"Original text:\n{sample_text}")
tokens = word_tokenize(sample_text)
print(f"Tokens:\n{tokens}")
stemmer = PorterStemmer()
stemmed_tokens = [stemmer.stem(word) for word in tokens]
print(f"Stemmed tokens:\n{stemmed_tokens}")

lemmatizer = WordNetLemmatizer()
lemmatized_tokens = [lemmatizer.lemmatize(word, pos='v') for word in tokens]
lemmatized_tokens_default = [lemmatizer.lemmatize(word) for word in tokens]

print(f"Lemmatized tokens (as verbs):\n{lemmatized_tokens}")
print(f"Lemmatized tokens (default - noun):\n{lemmatized_tokens_default}")