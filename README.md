<div align="center">

<img src="assets/logo.svg" alt="Projects at Scaler logo" width="120" />

# Projects at Scaler

**Ten applied ML and data-science case studies from the Scaler AI/ML programme: regression, classification, clustering, recommenders, RAG and computer vision.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF)

[Features](#features) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Results](#results) · [Roadmap](#roadmap)

<img src="assets/banner.svg" alt="Projects at Scaler: problem, clean and EDA, features, model with cross-validation, held-out test. Best result: Random Forest R2 0.9952 on CO2 emission." width="900">

</div>

> These are coursework case studies. Problem statements and datasets belong to Scaler; they are shared here as learning work, not production systems.

## Features

- Ten case studies covering regression, classification, clustering, recommenders, RAG and object detection
- Every result below is copied from an executed notebook output

Project gallery:

Each project lives in `Projects at Scaler/<name>/`. Results below are copied from the executed notebook outputs.

| | Project | Problem and approach | Key result | Status |
|---|---|---|---|---|
| 🖱️ | [Ad Click Prediction](Projects%20at%20Scaler/Ad%20Click%20Prediction) | Binary classification of ad clicks | Test CSV and a Colab PDF export only; the notebook is not in the repo | Data + PDF only |
| 🛒 | [Amazon Product Recommendation System](Projects%20at%20Scaler/Amazon%20Product%20Recommendation%20System) | Content-based, collaborative and hybrid recommenders for product strategy | Cleaned review data: 1,194 unique users and 1,351 unique products (notebook output) | Executed (28 of 47 code cells have output); input dataset is loaded from Colab, not in repo [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RijulBhardwaj/Projects-At-Scaler/blob/main/Projects%20at%20Scaler/Amazon%20Product%20Recommendation%20System/Amazon_Product_Recommendation_System_Industry_CaseStudy_Rijul_Bhardwaj.ipynb) |
| 📚 | [Build a Domain Specific RAG](Projects%20at%20Scaler/Build%20a%20Domain%20Specific%20RAG) | Chunk, embed (BGE-small), store in Milvus, retrieve and generate over HuggingFace docs | Template with 13 unfilled TODOs; the completed run is only in the Colab PDF | Student template, not executed |
| 🌍 | [CO2 Emission Case Study](Projects%20at%20Scaler/CO2%20Emission%20Case%20Study) | Regression: predict vehicle CO2 (g/km) | Best model Random Forest: test R2 0.9952, MAE 2.31, RMSE 4.15 (Ridge 0.9906, Lasso 0.9900, Linear 0.9887) | Executed [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RijulBhardwaj/Projects-At-Scaler/blob/main/Projects%20at%20Scaler/CO2%20Emission%20Case%20Study/CO2_Emission_Case_Study.ipynb) |
| 🎯 | [Case Study Ad Targeting Optimization](Projects%20at%20Scaler/Case%20Study%20Ad%20Targeting%20Optimization) | Unsupervised segmentation: PCA, autoencoder, KMeans | PCA kept 12 components; K=4 had the best silhouette (0.204) | Executed [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RijulBhardwaj/Projects-At-Scaler/blob/main/Projects%20at%20Scaler/Case%20Study%20Ad%20Targeting%20Optimization/Case_Study_Ad_Targeting_Optimization.ipynb) |
| 🎬 | [Case Study YouTube Shorts Performance Prediction](Projects%20at%20Scaler/Case%20Study%20YouTube%20Shorts%20Performance%20Prediction) | 3-class (High/Medium/Low) performance classification | XGBoost best on test: accuracy 0.95, macro F1 0.95, ROC AUC 0.995 (60 test rows) | Executed [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RijulBhardwaj/Projects-At-Scaler/blob/main/Projects%20at%20Scaler/Case%20Study%20YouTube%20Shorts%20Performance%20Prediction/Case_Study_YouTube_Shorts_Performance_Prediction.ipynb) |
| 🏏 | [IPL Business Case](Projects%20at%20Scaler/IPL%20Business%20Case) | Feature engineering, clustering and association rules on IPL matches 2008-2024 | 1,095 matches, 20 to 36 features; 157 association rules (top lift 1.194); toss winner won 50.83% of matches; silhouette 0.307 | Only the first cell has output (later cells unexecuted); data loaded from a URL [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RijulBhardwaj/Projects-At-Scaler/blob/main/Projects%20at%20Scaler/IPL%20Business%20Case/IPL_Business_Case%20%281%29.ipynb) |
| 📝 | [Predicting Sales from Campaign Data  Python  Feature Engineering  EDA](Projects%20at%20Scaler/Predicting%20Sales%20from%20Campaign%20Data%20%20Python%20%20Feature%20Engineering%20%20EDA) | Text-mining toolkit: NLTK/spaCy preprocessing, bag-of-words, word clouds | No headline metric | Executed (40 of 76 code cells); needs a .docx input not in repo [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RijulBhardwaj/Projects-At-Scaler/blob/main/Projects%20at%20Scaler/Predicting%20Sales%20from%20Campaign%20Data%20%20Python%20%20Feature%20Engineering%20%20EDA/text_mining.ipynb) |
| 🚗 | [Street View Privacy Protection System (License Plate Detection & Blurring)](Projects%20at%20Scaler/Street%20View%20Privacy%20Protection%20System%20%28License%20Plate%20Detection%20%26%20Blurring%29) | YOLOv8s license-plate detector for blurring | Dataset: 23,681 train / 999 val / 374 test images; 5 training runs saved (final run: 3 epochs, batch 8, 640 px). No mAP is recorded in the notebook | Executed, but paths are hard-coded to the author's machine; dataset images not in repo |
| 🗺️ | [Uncovering Hidden Country Segments for Global Development Strategy](Projects%20at%20Scaler/Uncovering%20Hidden%20Country%20Segments%20for%20Global%20Development%20Strategy) | Country clustering on development indicators | KMeans silhouette 0.330 vs Hierarchical 0.319 (Davies-Bouldin 0.806 vs 0.856) | Executed [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RijulBhardwaj/Projects-At-Scaler/blob/main/Projects%20at%20Scaler/Uncovering%20Hidden%20Country%20Segments%20for%20Global%20Development%20Strategy/Global_Development_Country_Segmentation_Notebook.ipynb) |

Colab badges open the notebook on GitHub; most notebooks ask you to upload the CSV from the same folder (`files.upload()`).

## Architecture

Shared workflow across the case studies:

```mermaid
flowchart LR
  A[Problem statement + dataset] --> B[Cleaning and EDA]
  B --> C[Feature engineering]
  C --> D[Model selection with CV]
  D --> E[Evaluation on held-out data]
  E --> F[Business recommendations]
```

## Results

See the "Key result" column in the gallery above; nothing is reported that is not in a notebook output.

## Tech stack

pandas, NumPy, scikit-learn, XGBoost, LightGBM, statsmodels, TensorFlow/Keras, yellowbrick, mlxtend, NLTK, spaCy, sentence-transformers, Milvus, Ultralytics YOLOv8, matplotlib, seaborn.

## Quickstart

```bash
git clone https://github.com/RijulBhardwaj/Projects-At-Scaler.git
cd Projects-At-Scaler
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Open any notebook under `Projects at Scaler/`. The notebooks were written for Google Colab and read CSVs via `files.upload()` or a path; adjust the path to the CSV in the same folder when running locally.

## Known gaps

- Ad Click Prediction: notebook missing (only data and a PDF export).
- Build a Domain Specific RAG: the committed notebook is the unfilled student template.
- Street View project: absolute Windows paths in the notebook and training args; image dataset not included.
- No licence file yet.

## Roadmap

- Add the missing Ad Click Prediction notebook and the completed RAG notebook
- Parameterise dataset paths so notebooks run locally without edits
- Record mAP for the YOLOv8s model
