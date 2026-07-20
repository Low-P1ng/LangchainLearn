from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_core.documents import Document

text = '''
from collections import Counter

def word_frequency(text):
    """
    Returns a dictionary containing the frequency
    of each word in the given text.
    """
    words = text.lower().split()
    cleaned_words = [
        word.strip(".,!?;:()[]{}\\"'")
        for word in words
    ]

    return Counter(cleaned_words)


def top_n_words(text, n=5):
    frequencies = word_frequency(text)
    return frequencies.most_common(n)


if __name__ == "__main__":
    sample_text = "Artificial Intelligence is transforming software development. AI helps developers write code, debug applications, automate repetitive tasks, and improve productivity. Python is one of the most popular programming languages for AI, machine learning, and data science."

    print("Word Frequencies:")
    print(word_frequency(sample_text))

    print("\\nTop Words:")
    print(top_n_words(sample_text, 5))
'''
doc = Document(page_content=text)

text_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=300,
    chunk_overlap=0,
)

result = text_splitter.split_text(text)
print(len(result))
print(result[1])
