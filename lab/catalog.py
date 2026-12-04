"""Inventory of every case study in the repo and how each is surfaced in the app."""
from __future__ import annotations

from dataclasses import dataclass, field

from .paths import (AD_CLICK_TEST_CSV, ADS_CSV, CO2_CSV, COUNTRY_CSV, PROJECTS, SHORTS_CSV,
                    PLATE_RUNS)

SV = "Street View Privacy Protection System (License Plate Detection & Blurring)"


@dataclass
class Case:
    slug: str
    title: str
    folder: str
    notebook: str            # notebook or PDF export that holds the work
    data: str                # one-line data status (shown in the inventory)
    data_ok: bool            # True when the data needed for an interactive page is in the repo
    question: str
    technique: str
    page: str                # app page title
    interactive: bool
    approach: list[str] = field(default_factory=list)   # for summary pages
    blocked: str = ""        # why there is no interactive page
    extra_files: list[str] = field(default_factory=list)  # other files in the folder to link

    @property
    def folder_path(self):
        return PROJECTS / self.folder


CASES: list[Case] = [
    Case("co2", "CO2 Emission Case Study", "CO2 Emission Case Study",
         "CO2_Emission_Case_Study.ipynb", "CO2_Emissions.csv (7,385 rows) in repo", CO2_CSV.exists(),
         "Which vehicle specifications drive CO2 emissions, and can we predict them?",
         "EDA, VIF, Ridge/Lasso/Random Forest regression", "CO2 Emissions", True,
         extra_files=["co2-emission-case-study.pdf", "Dataset_Description.pdf",
                      "CO2_Emission_Approach_Document.docx"]),
    Case("shorts", "YouTube Shorts Performance", "Case Study YouTube Shorts Performance Prediction",
         "Case_Study_YouTube_Shorts_Performance_Prediction.ipynb",
         "youtube_shorts_performance_dataset.csv (300 rows) in repo", SHORTS_CSV.exists(),
         "What drives a Short's engagement, and can we predict it before publishing?",
         "Engagement tertiles, Logistic/Random Forest classification", "YouTube Shorts", True,
         extra_files=["tube-shorts-performance-prediction.pdf",
                      "Dataset Description_ YouTube Shorts Performance Prediction.pdf",
                      "YouTube Shorts Performance Prediction_ Approach Document.pdf"]),
    Case("ads", "Ad Targeting Optimization", "Case Study Ad Targeting Optimization",
         "Case_Study_Ad_Targeting_Optimization.ipynb", "ad_click_dataset.csv (10,000 rows) in repo",
         ADS_CSV.exists(), "Which user segments exist, and do they differ in click-through rate?",
         "PCA + K-Means segmentation (notebook adds an autoencoder)", "Ad Targeting", True,
         extra_files=["Ad Targeting Optimization_ Approach Document (Unsupervised ML + Deep Learning).pdf",
                      "Ad Targeting Systems_ Dataset Overview.pdf"]),
    Case("countries", "Hidden Country Segments", "Uncovering Hidden Country Segments for Global Development Strategy",
         "Global_Development_Country_Segmentation_Notebook.ipynb", "Country-data.csv (167 countries) in repo",
         COUNTRY_CSV.exists(), "Which groups of countries need development aid most?",
         "Scaling, PCA, K-Means, hierarchical, DBSCAN", "Country Segments", True,
         extra_files=["Approach Doc.pdf"]),
    Case("ipl", "IPL Business Case 2008-2024", "IPL Business Case", "IPL_Business_Case (1).ipynb",
         "Not in repo: CSV is downloaded at runtime from the notebook's public URL", False,
         "How do teams, toss, venues and players shape IPL results, and can matches be predicted?",
         "Team/toss/venue analytics, logistic win model with season-based hold-out", "IPL Analytics", True,
         extra_files=["ProblemStatement.md"]),
    Case("adclick", "Ad Click Prediction", "Ad Click Prediction", "ad_click_prediction.ipynb - Colab.pdf",
         "Only the unlabeled test file (128,858 rows, no click column); 463k-row train file missing",
         False, "Will a user click an ad impression (imbalanced, ~14:1)?",
         "Feature engineering, SMOTE, LR/DT/RF/GBM/XGBoost", "Ad Click Prediction", False,
         approach=[
             "Loads a 463,291-row training file and the 128,858-row test file (session, user, product, "
             "campaign and webpage ids, product categories, user demographics, `var_1`).",
             "Finds a class imbalance of 13.79 : 1 (no click : click) and answers it with SMOTE and "
             "recall-oriented thresholds.",
             "Compares Logistic Regression, Decision Tree, Random Forest, Gradient Boosting and XGBoost on "
             "a validation split (92,659 rows). The PDF reports ROC-AUC of about 0.98 for all five models "
             "(best: Gradient Boosting 0.981; XGBoost has the best F1 at 0.696).",
             "A click-rate feature (`user_product_ctr`) tops its importance list. Whether it is computed "
             "without label leakage cannot be checked here because the training file is not in the repo.",
         ],
         blocked="The training file with the `click` label is not in the repo; the included test file has "
                 "no label, so no model or held-out metric can be reproduced.",
         extra_files=["Ad_Click_prediciton_test.csv"]),
    Case("amazon", "Amazon Product Recommendation", "Amazon Product Recommendation System",
         "Amazon_Product_Recommendation_System_Industry_CaseStudy_Rijul_Bhardwaj.ipynb",
         "amazon.csv missing (notebook reads it; Google Drive link in ProblemStatement.md)", False,
         "What should an e-commerce site recommend to new and returning users?",
         "Content-based (TF-IDF), user-item collaborative filtering, hybrid", "Amazon Recommender", False,
         approach=[
             "**Section A, cleaning:** types, ratings and prices parsed, duplicates and missing values handled.",
             "**Section B, EDA:** buying patterns, user engagement, and three product-strategy insights.",
             "**Section C, content-based filtering:** TF-IDF over product metadata (name, category, "
             "description) with cosine similarity.",
             "**Section D, collaborative filtering:** user-item matrix from ratings with cosine similarity.",
             "**Section E, hybrid:** blends both to cover cold-start items and users.",
             "**Section F, strategy:** content-based for new users and unrated products, collaborative for "
             "returning users, hybrid in production; deployment architecture and monitoring.",
         ],
         blocked="`amazon.csv` is not in the repo, so no recommender can be trained or evaluated here.",
         extra_files=["ProblemStatement.md"]),
    Case("rag", "Domain-Specific RAG", "Build a Domain Specific RAG", "Copy_of_RAG_Assignment_Student.ipynb",
         "Hugging Face dataset m-ric/huggingface_doc, loaded by the notebook (not in repo)", False,
         "Can an assistant answer questions about Hugging Face docs using retrieved context?",
         "Chunking, BGE-small embeddings, Milvus vector search, LLM generation", "RAG Pipeline", False,
         approach=[
             "**Data:** `m-ric/huggingface_doc` from the Hugging Face Hub.",
             "**Chunking:** overlapping text chunks (chunk size 1,000 in the notebook).",
             "**Embeddings:** `BAAI/bge-small-en-v1.5` via sentence-transformers, batched.",
             "**Vector store:** Milvus (local file-backed client) collection searched by inner product.",
             "**Retrieval and generation:** top-k chunks go into a prompt for Phi-3-mini, Qwen2 or a hosted "
             "model (the notebook invites OpenAI or Claude).",
         ],
         blocked="A working pipeline needs the full docs dataset, an embedding model download, a vector "
                 "database and an LLM key, which is not a small addition, so it is documented here rather "
                 "than shipped half-working. The student notebook is a template; the completed run is the PDF.",
         extra_files=["RAG_Assignment_Complete.ipynb - Colab.pdf"]),
    Case("sales", "Text Mining (Campaign Text)", "Predicting Sales from Campaign Data  Python  Feature Engineering  EDA",
         "text_mining.ipynb", "Input .docx not in repo; no metrics produced", False,
         "How do you turn raw campaign text into clean tokens and features?",
         "Tokenisation, stop-words, stemming/lemmatisation, TF-IDF, word clouds", "Text Mining", False,
         approach=[
             "Reads a Word document with `docx2txt`.",
             "Cleans text (URLs, punctuation, case), tokenises, removes stop-words with NLTK and spaCy.",
             "Compares stemming and lemmatisation.",
             "Builds bag-of-words and TF-IDF matrices with scikit-learn and draws word clouds.",
             "Despite the folder name, the notebook does not predict sales; it is a preprocessing tutorial.",
         ],
         blocked="The source document is not in the repo and the notebook trains no model, so there is "
                 "nothing to explore interactively.",
         extra_files=["README.md"]),
    Case("plates", "Street View License Plate Blurring", SV, "main.ipynb",
         "No images in repo; yolov8s.pt weights and 5 training-run folders (2 with sample images) present",
         False, "Can license plates be detected and blurred automatically to protect privacy?",
         "YOLOv8-S object detection, selective Gaussian blur", "License Plate Blurring", False,
         approach=[
             "Converts normalised YOLO boxes to pixel coordinates for OpenCV.",
             "Overlays boxes on raw images as a pre-training annotation check.",
             "Fine-tunes YOLOv8-S (single class `license_plate`; the recorded run used 3 epochs, batch 8, "
             "640 px) and blurs only inside each detected box.",
             "Argues for YOLOv8 over two-stage detectors for real-time throughput and for YOLOv8-S as the "
             "speed/accuracy compromise, and ranks annotation quality as the biggest factor in blur reliability.",
         ],
         blocked="The image dataset is not in the repo, so detection cannot be run or scored here. "
                 "Running YOLO would also need the heavy `ultralytics`/PyTorch stack.",
         extra_files=["Approach Document_ License Plate Detection & Blurring.pdf", "Dataset Description_.pdf",
                      "vertopal.com_main.pdf", "data.yaml"]),
]
BY_SLUG = {c.slug: c for c in CASES}


def notebook_files(case: Case):
    return [case.folder_path / n for n in [case.notebook] if (case.folder_path / n).exists()]


def plate_images():
    """Training-run images that ship in the repo (label statistics and a sample batch)."""
    out = []
    for run in ("train5", "train4"):
        for name in ("labels.jpg", "train_batch0.jpg"):
            p = PLATE_RUNS / run / name
            if p.exists():
                out.append((f"{run}/{name}", p))
        if out:
            break
    return out
