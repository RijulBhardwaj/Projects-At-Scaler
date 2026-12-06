# Decisions (v2 upgrade pass)

## Research (URLs consulted)
- Ad-click schema search: https://huggingface.co/datasets/reczoo/Criteo_x4, https://huggingface.co/datasets/aditagar/ads-ml-lab-week01 (Criteo, a different dataset, CC BY-NC-SA); no public mirror of the case study's train file was found.
- Cricsheet (ball-by-ball, ODC-By): https://cricsheet.org/downloads/ipl_csv2.zip ; context: https://arxiv.org/pdf/2608.14696 (calibration of win-probability models), IPL second-innings state models built on Cricsheet.
- Hybrid retrieval with RRF (no tuning, k=60): https://www.elastic.co/search-labs/blog/improving-information-retrieval-elastic-stack-hybrid
- HF Hub API used to find licensed assets: plates `morsetechlab/yolov11-license-plate-detection` (AGPL-3.0), eval set `sonnetechnology/license-plate-text-recognition-full` (CC BY 4.0), Amazon mirror `jason1966/ahmedsayed564_amazon-sales-dataset` (licence "unknown").
- Takeaways: users of win-probability tools (ESPNcricinfo-style) value calibration and a visible what-if; RAG users complain about unverifiable answers (hence cited passages and key-optional answers); privacy-blur tools are judged on recall of plates, and cloud APIs on cost per image.
- Persona: an analyst at a cricket franchise or media desk who needs "who is winning right now and why", and a data-privacy engineer who must blur street imagery.

## Elephant / goldfish table
| Item | Elephant (what we know) | Goldfish (10-second view) | Verdict |
|---|---|---|---|
| 5 original interactive pages | Tested, honest metrics, fast | Clear | KEEP |
| IPL pre-match win model | 46.5% vs 52.1% baseline, cannot work with match-level data | Looks broken | IMPROVE: kept, plus in-play model that beats baseline |
| IPL in-play win probability (Cricsheet) | 7 MB download, 136k rows, label derivable from scores | Instantly useful | ADD |
| Amazon recommender | Mirror has no per-user ratings; many users have 1 product; licence unknown | "Recommend products" is clear | ADD (runtime download, licence shown) |
| RAG over repo PDFs | 395 chunks, fits in NumPy; fastembed model 130 MB, ~600 MB peak RAM | Ask a question, get cited passages | ADD |
| License plates | Repo `yolov8s.pt` is COCO weights, no plate class; PyTorch too heavy for 1 GB | Upload photo, see blur | ADD with ONNX detector + RapidOCR |
| Text mining | Notebook .docx not public | Paste/upload text, see cleaning | ADD (runs on repo PDFs or upload) |
| Ad click prediction | Train file not publicly mirrored | Summary only | KEEP as summary (no data found) |
| Milvus / TensorFlow autoencoder | Heavy, not deployable on 1 GB | n/a | CUT |
| Summary pages for amazon/rag/plates/sales | Superseded | Redundant | CUT (notebook links retained on the new pages) |
