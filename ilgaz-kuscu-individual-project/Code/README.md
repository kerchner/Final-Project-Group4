# Code

This folder holds the code for my part of the Group 4 project: human promoter detection on the prom_300_all dataset (GUE benchmark), 300-letter DNA sequences labeled promoter (1) or not promoter (0). The code explores the data, checks how the dataset was built, trains a k-mer logistic regression and order models, trains a BiGRU with attention, and builds the report PDF.

All steps read the cleaned data in Code/data/prom_300_all at the top of the repository. The same files live in Code/Ilgaz, where the relative data paths work as written. To run them from this folder, change the data path at the top of each notebook or script from ../data/prom_300_all to ../../Code/data/prom_300_all.

Run order

1. step1_eda.ipynb: exploratory analysis. Checks file sizes, duplicates and leakage between splits, letter composition, GC and AT skew, CpG, sequence complexity, base preferences by position, core promoter motifs (TATA, Inr, GC box), k-mers, split consistency, correlations with the label, PCA and t-SNE, and simple one-feature baselines. It also finds how the non-promoters were built. About 2 minutes on a laptop.

2. step2_logreg.ipynb: logistic regression on k-mer counts and TF-IDF, k from 3 to 6, C in {0.01, 0.1, 1}. The best setting is chosen on dev and scored on test once. Writes results/logreg_dev_grid.csv and results/logreg_mcc_by_k.png.

3. step2b_order_models.ipynb: tests how much of the signal comes from letter order. A shuffle control (same letters, order removed), anagram k-mers, Markov chain classifiers of order 0 to 8, and AR and ARMA models on numeric encodings of the letters. Writes the results/order_*.png figures.

4. step3_gru_attention.ipynb: a bidirectional GRU on single letters with mean or attention pooling, with and without reverse-complement training, plus a strand check and the attention weights by position. Needs PyTorch and was run on Google Colab (T4 GPU). On Colab it downloads the data from the GitHub repository.

5. step4_data_quality.py: groups the non-promoters by how they were built (8 of 20 blocks kept from a promoter, or other DNA), tests sequence entropy as a shortcut feature, and scores the 6-mer logistic regression on each group. About a minute on a laptop. Writes results/data_quality_*.csv.

6. make_slide_figures.py: draws my figures for the group presentation into Final-Group-Presentation/img. Run it from Code/Ilgaz.

7. make_report.py: builds the individual report PDF (text, charts and LaTeX equations). Usage: python make_report.py ilgaz-kuscu-final-project.pdf. Needs Playwright with Chromium, plus pdflatex and pdftocairo.

Findings notes

EDA_findings.md, LogReg_findings.md, GRU_attention_findings.md and Data_quality_findings.md summarize the numbers from the notebooks and step4_data_quality.py. GENOMICS_PRIMER.md covers the biology needed to read them.

Outputs

results/ holds every figure and table the code writes.

Requirements

pandas, numpy, scipy, scikit-learn, matplotlib, joblib and jupyter for all steps; torch for step3_gru_attention.ipynb; statsmodels for the ARMA part of step2b_order_models.ipynb; playwright and a LaTeX install for make_report.py.

AI use: Claude helped write and debug this code. I ran every step and checked the numbers.
