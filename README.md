<div align="center">

<table>
<tr>
<td width="170" align="center"><img src="assets/mascot.svg" width="140" alt="Cartoon orange notebook wearing a graduation cap, with a ten badge, holding a pencil."></td>
<td>
<h1>Projects at Scaler</h1>
<b>Ten applied ML case studies: regression, classification, clustering,</b><br>
<b>recommenders, RAG and computer vision.</b>
</td>
</tr>
</table>

<p align="center">
<a href="#quickstart"><img src="https://img.shields.io/badge/QUICK_START-RUN_IT-22C55E?style=for-the-badge&labelColor=0D1117" alt="QUICK START: RUN IT"></a>
<a href="#features"><img src="https://img.shields.io/badge/CASE_STUDIES-10-F97316?style=for-the-badge&labelColor=0D1117" alt="CASE STUDIES: 10"></a>
<img src="https://img.shields.io/badge/PYTHON-3.10%2B-3776AB?style=for-the-badge&labelColor=0D1117" alt="PYTHON: 3.10+">
<a href="#results"><img src="https://img.shields.io/badge/BEST_R2_%28CO2%29-0.9952-16A34A?style=for-the-badge&labelColor=0D1117" alt="BEST R2 (CO2): 0.9952"></a>
<img src="https://img.shields.io/badge/STACK-JUPYTER_%2B_SCIKIT--LEARN-F37626?style=for-the-badge&labelColor=0D1117" alt="STACK: JUPYTER + SCIKIT-LEARN">
</p>
<p align="center">
<img src="https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white" alt="Jupyter">
<img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white" alt="scikit-learn">
<img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white" alt="TensorFlow">
<img src="https://img.shields.io/badge/YOLOv8-00B8D9?style=flat" alt="YOLOv8">
<img src="https://img.shields.io/badge/Milvus-00A1EA?style=flat" alt="Milvus">
<img src="https://img.shields.io/badge/XGBoost-1A8CFF?style=flat" alt="XGBoost">
</p>
<!-- LIVE_DEMO -->
<p align="center">
<a href="https://github.com/RijulBhardwaj/projects-at-scaler/actions/workflows/ci.yml"><img src="https://github.com/RijulBhardwaj/projects-at-scaler/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
<a href="https://share.streamlit.io/deploy?repository=RijulBhardwaj/projects-at-scaler&branch=main&mainModule=streamlit_app.py"><img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Deploy to Streamlit"></a>
</p>

<img src="https://readme-typing-svg.demolab.com/?font=Fira+Code&color=22C55E&background=0D1117&width=600&center=true&vCenter=true&lines=jupyter+lab" alt="Animated terminal line typing: jupyter lab">

<img src="assets/story.svg" width="100%" alt="Comic strip: a notebook mascot faces ten messy datasets, follows a clean-EDA-features-CV workflow, and the best result is a Random Forest with R2 0.9952 on CO2 emission.">

[Features](#features) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Results](#results) · [Roadmap](#roadmap)

<img src="assets/banner.svg" alt="Projects at Scaler: problem, clean and EDA, features, model with cross-validation, held-out test. Best result: Random Forest R2 0.9952 on CO2 emission." width="900">

</div>

**Projects at Scaler** collects ten coursework case studies (Jupyter notebooks and PDF exports) and a **Case Study Lab**, a multipage Streamlit app that turns them into something you can explore, test and compare. Where a notebook's headline score is misleading, the app says so and shows a corrected, held-out number.

**Live app:** [rijulbhardwaj-projects-at-scaler-streamlit-app-ccr-89469-x2bld2.streamlit.app](https://rijulbhardwaj-projects-at-scaler-streamlit-app-ccr-89469-x2bld2.streamlit.app/)

> These are coursework case studies. Problem statements and datasets belong to Scaler; they are shared as learning work, not production systems.

## Features

- **Ten case studies** across regression, classification, clustering, recommenders, RAG and object detection, each with an executed notebook or an honest status note.
- **Interactive Case Study Lab** with a page per case study: filter the data, view the key charts, check held-out model metrics and read insights computed live.
- **Honest evaluation.** Every model page shows a train/test split and, where relevant, cross-validation on the training split only; model choice never touches the test split.
- **Leakage and duplicate checks.** The YouTube Shorts and Ad Targeting pages expose problems in the original notebooks (see Key findings below).
- **IPL in-play win probability** from ball-by-ball data, with a what-if box.
- **Hybrid RAG over the case-study PDFs** (BM25 plus dense retrieval) with cited passages; an answer is written only if you paste your own Anthropic or OpenAI key.
- **License-plate blurring** with an ONNX detector and OCR: upload street photos and download blurred output.
- **No API key needed** for any analysis; keys are never stored.

## Use cases

- **Cricket franchise or media desk:** calibrated in-play win probability with a what-if box, instead of a pre-match model that cannot beat a coin flip.
- **Data-privacy engineer:** upload street photos, get plates blurred, with measured detector recall.
- **E-commerce analyst:** cold-start and returning-user recommendations with an honest held-out comparison.
- **Student or reviewer:** ask questions of the case-study documents and see the cited passages; check which notebook scores survive a leakage audit.

## Case Study Lab

| Home | CO2 model (held-out) |
|---|---|
| ![Home](docs/screenshots/home.png) | ![CO2 model tab](docs/screenshots/co2-model.png) |
| **Country segments** | **YouTube Shorts (leakage check)** |
| ![Country segments](docs/screenshots/countries.png) | ![Shorts model tab](docs/screenshots/shorts-model.png) |

### Case study index

| Case study | Question | Technique | App page |
|---|---|---|---|
| CO2 Emission | Which vehicle specs drive CO2, and can we predict it? | EDA, VIF, Linear/Ridge/Lasso/Random Forest | **CO2 Emissions** (interactive) |
| YouTube Shorts Performance | What drives engagement, and is it predictable before publishing? | Engagement tertiles, Logistic/Random Forest | **YouTube Shorts** (interactive) |
| Ad Targeting Optimization | Which user segments exist and do they differ in CTR? | One-hot + PCA + K-Means (notebook adds an autoencoder) | **Ad Targeting** (interactive) |
| Hidden Country Segments | Which countries need development aid most? | Scaling, PCA, K-Means, hierarchical, DBSCAN | **Country Segments** (interactive) |
| IPL Business Case | How do teams, toss and venues shape results; can matches be predicted? | Descriptive analytics, logistic win model | **IPL Analytics** (interactive; match analytics plus in-play win probability from ball-by-ball data) |
| Ad Click Prediction | Will a user click an ad impression? | SMOTE, LR/DT/RF/GBM/XGBoost | Ad Click Prediction (summary; train file not found publicly) |
| Amazon Product Recommendation | What should be recommended to new and returning users? | Content-based, collaborative, hybrid | **Amazon Recommender** (interactive; public HF mirror, runtime download) |
| Domain-Specific RAG | Can an assistant answer Hugging Face docs questions with retrieved context? | Chunking, BGE embeddings, Milvus, LLM | **RAG over the PDFs** (interactive; fastembed + BM25, no Milvus) |
| Street View License Plates | Can plates be detected and blurred automatically? | YOLOv8-S detection + selective blur | **License Plate Blurring** (interactive; ONNX detector + OCR) |
| Text Mining (campaign text) | How is raw campaign text cleaned and vectorised? | NLTK/spaCy preprocessing, TF-IDF | **Text Mining** (interactive; repo PDFs or your upload) |

## Architecture

The shared workflow behind every case study:

```mermaid
flowchart LR
  A["Problem statement and dataset"] --> B["Cleaning and EDA"]
  B --> C["Feature engineering"]
  C --> D["Model selection with CV"]
  D --> E["Evaluation on held-out data"]
  E --> F["Business recommendations"]
```

How the app is wired:

```mermaid
flowchart LR
  S["streamlit_app.py (st.navigation)"] --> V["views/ page UIs"]
  V --> LAB["lab/ logic: loading, filters, insights, models"]
  LAB --> CAT["lab/catalog.py inventory"]
  CAT --> V
```

### Design notes

- `streamlit_app.py` is a thin entry point (`st.navigation`). `views/` holds the page UIs and `lab/` holds
  the importable logic (loading, filters, insights, models). `lab/catalog.py` is the inventory that drives
  the home page and the summary pages.
- Models are trained on first use and cached. Every model page shows a train/test split, and where relevant
  cross-validation on the training split only; model choice never uses the test split.
- No API key is needed for any analysis. The RAG page retrieves cited passages without one and writes an answer
  only if you paste your own Anthropic (default `claude-sonnet-5-5`, cheap `claude-haiku-5-5`) or OpenAI key in the
  sidebar (or set `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` in Streamlit secrets). Keys are never stored.

## Quickstart

### Run the app

```bash
git clone https://github.com/RijulBhardwaj/Projects-At-Scaler.git
cd Projects-At-Scaler
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Run the notebooks

```bash
pip install -r requirements-notebooks.txt
jupyter lab
```

Open any notebook under `Projects at Scaler/`. The notebooks were written for Google Colab and read CSVs via `files.upload()` or a path; point the path at the CSV in the same folder when running locally.

### Tests

```bash
pip install -r requirements-dev.txt
pytest -m "not network"
ruff check .
```

The suite combines logic tests (`tests/test_logic.py`, `tests/test_v2.py`) with an `AppTest` smoke test per page (`tests/test_pages.py`); no network or LLM is needed. CI (`.github/workflows/ci.yml`) runs `ruff`, `pytest -m "not network"` and a `bandit` scan on every push and pull request.

### Deploy (Streamlit Community Cloud)

One tap: [Deploy to Streamlit](https://share.streamlit.io/deploy?repository=RijulBhardwaj/projects-at-scaler&branch=main&mainModule=streamlit_app.py). Main file `streamlit_app.py`, branch `main`, Python 3.13. Dependencies come from `requirements.txt` (CPU-only, ONNX instead of PyTorch) and `packages.txt` (`libgl1` for OpenCV). Optional secrets: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` (RAG answers only). First use of each page downloads its data or models (plates about 70 MB, RAG embedding model 130 MB, Cricsheet 7 MB), and the first CO2 model training takes about 20 s per variant.

## Results

Metrics below are measured by this repo's own code in the app, on held-out data unless stated; the notebook results further down are copied from executed notebook outputs.

| Page | Metric | Measured on |
|---|---|---|
| CO2 | Random Forest R2 0.993, MAE 2.7 g/km, RMSE 4.9 g/km (with fuel consumption); R2 0.946, MAE 10.0 g/km (design-stage, no fuel consumption) | 20% held-out vehicles (1,257 of 6,282 after de-duplication) |
| YouTube Shorts | Features known before publishing: CV macro-F1 0.30 (Logistic) and 0.28 (Random Forest) against a chance level of 0.33; the notebook's feature set reaches test accuracy 0.93-0.98 | 5-fold CV on 240 Shorts; stratified test split of 60 Shorts (one standard error about 6 points) |
| Ad Targeting | Silhouette about 0.13 at K=3; held-out CTR lift from targeting the top segment +2.7 points (standard error 1.3) | In-sample for silhouette; 30% held-out users for CTR (7,147 users after de-duplication) |
| Country Segments | K-Means silhouette 0.33 (K=5, 5 PCA components), hierarchical 0.32 | In-sample (clustering has no held-out set) |
| IPL (pre-match, v1) | Win model accuracy 46.5%, ROC AUC 0.46 vs 52.1% majority baseline; rolling backtest 46.7% vs 48.8% | Seasons 2023-2024 (144 matches), training on earlier seasons; backtest over 2020-2024 |
| IPL (in-play, v2) | Chasing team win probability: accuracy 81.0%, ROC AUC 0.915, log loss 0.404 vs 53.4% / 0.50 / 0.691 for always predicting the training chase-win rate (scoreboard logistic: 81.0%, 0.917, 0.407; adding momentum and Elo did not help: log loss 0.411). Mid-range probabilities are under-confident in 2024-2026 | 23,814 deliveries from 208 held-out chases in seasons 2024-2026, trained on 969 earlier chases (Cricsheet ball-by-ball) |
| Amazon (v2) | Leave-one-out Hit@10: content 82.7%, collaborative 79.5%, hybrid 84.0%, popularity 0%; the harder score excluding near-duplicate variants is shown on the page (243 of 600 users) | 600 random reviewers with 2+ products (seed 0); 1,351 products, 9,050 reviewers, 10,604 pairs; no star ratings in the data |
| RAG (v2) | Document-level hit@5: 100% for BM25, dense and hybrid; MRR@5 0.94 / 0.92 / 0.93 | 17 hand-written questions over 395 chunks of 13 repo PDFs; small and easy, so the modes are not significantly different |
| License plates (v2) | Detection precision 100%, recall 99.3%, AP@0.5 0.993; OCR exact match 24.5%, label contained in the read 34.0%, character similarity 0.58 | 150 random test images (153 plates) of a CC BY 4.0 set; the detector's own training data is undocumented so detection may be optimistic; OCR labels are partial or noisy |

### Key findings

- **YouTube Shorts leakage.** The notebook's 0.95 accuracy uses likes, comments, shares and views as
  features, while the target is defined from exactly those columns. Without them the model is at chance.
- **Ad CTR is inflated by duplicates.** 2,853 of the 10,000 ad rows are exact duplicates and skew toward
  clicks; the app removes them (CTR 51.0% instead of 65%).

### Notebook results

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

### Limitations and known gaps

- The IPL CSV is not in the repo (the notebook downloads it from a public URL). The page downloads it once
  at runtime with a 30 s timeout and caches it in `.cache/`; if the download fails it shows the error and
  offers a file upload. The file is match-level, so there is no ball-by-ball player analytics.
- The CO2 app drops the high-cardinality `Model` column the notebook keeps (about 2,000 near-unique names).
- The IPL in-play model ignores DLS-revised targets (not in the data) and drops shortened, tied and abandoned matches.
- The ad-targeting autoencoder from the notebook is not reproduced (it needs TensorFlow).
- Ad Click Prediction is still a summary page: no public copy of its 463k-row train file was found (the Criteo sets on Hugging Face are a different dataset).
- Datasets are downloaded at runtime and never committed: the Amazon mirror's licence field is `unknown` (shown on the page), Cricsheet is ODC-By, the plate test set is CC BY 4.0, and the plate detector weights are AGPL-3.0.
- The `yolov8s.pt` under `Projects at Scaler/Street View Privacy Protection System (License Plate Detection & Blurring)/` is the generic COCO checkpoint; the plate page uses a published plate detector instead.
- Small data (300 Shorts, 167 countries) means wide uncertainty; metrics are labelled accordingly.
- Ad Click Prediction: the notebook is missing (only data and a PDF export).
- Build a Domain Specific RAG: the committed notebook is the unfilled student template.
- Street View project: absolute Windows paths in the notebook and training args; image dataset not included.

## Project structure

```text
streamlit_app.py       Streamlit entry point (st.navigation)
views/                 One module per app page
lab/                   Importable logic: loaders, filters, models, catalog
tests/                 Logic tests and per-page AppTest smoke tests
docs/                  Screenshots and DECISIONS.md (v2 research and decisions)
assets/                README mascot, banner and story images
Projects at Scaler/    The ten case-study notebooks, data and PDFs
.github/workflows/     CI (ruff, pytest, bandit)
```

## Tech stack

Streamlit and Plotly (app); pandas, NumPy, scikit-learn, XGBoost, LightGBM, statsmodels, TensorFlow/Keras, yellowbrick, mlxtend, NLTK, spaCy, sentence-transformers, Milvus, Ultralytics YOLOv8, matplotlib, seaborn.

## Roadmap

- Add the missing Ad Click Prediction notebook and the completed RAG notebook
- Parameterise dataset paths so notebooks run locally without edits
- Record mAP for the YOLOv8s model

## Data and licences

Datasets are downloaded at runtime and never committed (see Limitations for per-source licences). Problem statements and datasets belong to Scaler. The repository has no licence file yet.

<!-- ai-profile:start -->
## Author

Built by **Rijul Bhardwaj**, AI Engineer at Accion Labs (Bengaluru, India).

[Portfolio](https://personal-website.rijul-ec21.workers.dev/) · [GitHub](https://github.com/RijulBhardwaj) · [LinkedIn](https://www.linkedin.com/in/rijul-bhardwaj-22206629a)

To cite this project, use **Cite this repository** on the GitHub page (from `CITATION.cff`).
<!-- ai-profile:end -->
