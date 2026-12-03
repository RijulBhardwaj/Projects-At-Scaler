# Text Mining Notebook

`text_mining.ipynb` walks through classic text-mining steps on a document read with `docx2txt`: tokenisation, stop-word removal (NLTK and spaCy), stemming/lemmatisation, bag-of-words / TF-IDF with scikit-learn, and word clouds.

Install: `pip install nltk spacy docx2txt pandas matplotlib wordcloud scikit-learn` then `python -m spacy download en_core_web_sm`.

The input .docx is not included in the repo, and no model metrics are produced. (The earlier README here described Word2Vec, LDA and a `src/` layout that do not exist in this repo; it was replaced.)
