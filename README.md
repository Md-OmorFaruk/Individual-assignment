# Individual-assignment
### **Important: Before Running the Notebook**

Please upload the provided CSV dataset to Google Colab before running the `.ipynb` notebook. Once the dataset has been uploaded, select **Runtime → Run all** to execute all cells and reproduce the model results, performance metrics and visualisations.
Binary Classification Using Random Forest and XGBoost
MLNN Individual Assignment — 2026A
Student name: Md. Omor Faruk
Student ID: 25047371
GitHub repository: https://github.com/Md-OmorFaruk/Individual-assignment
1. Datasets preparation and exploratory analysis
This study compares Random Forest (RF) and XGBoost for predicting the recorded binary diabetes outcome (0 = negative, 1 = positive). Two GenAI-assisted workflows, ChatGPT and Claude, were evaluated for data preparation, implementation and predictive performance on the supplied workbook (Data sheet). The work is an academic classification experiment, not a clinical diagnostic system.
The actual header follows a blank spreadsheet row. After reading it correctly, the raw data contained 776 records, eight inputs and one target. The inputs were pregnancy count, glucose, blood pressure, skin thickness, insulin, BMI, diabetes pedigree function and age. Quotation marks, decimal commas and unit suffixes caused some numerical values to be read as text.
Both workflows repaired numerical strings instead of discarding them. ChatGPT’s audit retained 377 valid text-formatted predictor cells. The word “zero” was parsed first; zero pregnancy counts remained valid, but zero measurements in glucose, blood pressure, skin thickness, insulin and BMI were treated as missing. Placeholders (“?”, “missing”), the blood-pressure sentinel −999 and ages −25 and 500 were marked missing rather than dropping their records. Multiple target encoding were mapped to 0 or 1. Eight duplicate rows were removed before splitting, leaving 768 unique labeled records.
The cleaned datasets contains 500 negative (65.1%) and 268 positive (34.9%) records. Only 300 records have complete predictors; dropping incomplete rows would remove 468 labelled records. Both workflows therefore retained records and imputed missing predictors inside their model pipelines.

Figure 1. Class balance and missingness after cleaning (Claude notebook, all 768 records).
Insulin has the highest missingness (410/768, 53.4%), followed by skin thickness (227/768, 29.6%). This motivates missing-value handling and caution when interpreting these predictors.


2. Exploratory data analysis
Figures 2 and 3 use the common ChatGPT training subset (537 records), so interpretation does not depend on held-out test labels. Missing observations are excluded from plots rather than filled with artificial values.

Figure 2. Observed distributions of glucose, age and BMI by outcome (ChatGPT).
The box-plots show differences between class medians but substantial overlap: no single predictor perfectly separates the two classes. Right-skewed predictors, notably insulin and diabetes pedigree, support the use of median imputation. Tree-based models do not require feature scaling.

Figure 3. Pearson correlations based on available training pairs (ChatGPT).
Glucose has the largest absolute correlation with the target (r = 0.51). Skin thickness–BMI (r = 0.65) and glucose–insulin (r = 0.60) also correlate. Correlation is descriptive: it does not establish causation, and correlated features can share importance. Claude’s full-data Spearman heatmap likewise ranked glucose highest (ρ = 0.489).


3. Model architecture and implementation
Random Forest averages predictions from decision trees fitted to bootstrap samples, with random feature selection at splits. This reduces variance relative to a single tree. XGBoost builds trees sequentially to improve a regularize binary logistic objective; learning rate, depth, subsampling and regularisation govern model complexity.
Data preparation and experimental design
Both implementations used stratified 70:30 (537 training, 231 test) and 80:20 (614 training, 154 test) splits with seed 42. ChatGPT nested the smaller training set within the larger one and used the smaller training set for EDA. Claude generated each stratified split separately with the same seed and used descriptive full-dataset EDA. Consequently, the 80:20 holdouts are not identical between workflows.
Median imputation was part of each scikit-learn pipeline and fitted only on training folds and final training data, preventing leakage from global imputation. ChatGPT added missingness indicators; Claude used median imputation without indicators. Models used the eight numerical inputs; no scaling or one-hot encoding was necessary.
Hyperparameter tuning
ChatGPT searched 16 candidates per model/split using grid search, maximising five-fold stratified CV macro F1. Claude used 40 random candidates per model/split and ROC-AUC as the refit criterion; its broader search included XGBoost’s minimum child weight, column sampling, gamma, L2 regularisation and class weighting. Both approaches refit the selected estimator on the training set.
Table 1. Selected ChatGPT hyperparameters and mean validation macro F1.
Split	Model	Selected hyperparameters	CV F1
70:30	RF	100 trees; unlimited depth; leaf ≥4; balanced weights	0.749
70:30	XGB	100 trees; depth 2; rate 0.03; subsample 0.8	0.744
80:20	RF	100 trees; depth 4; leaf ≥4; balanced weights	0.733
80:20	XGB	200 trees; depth 4; rate 0.10; subsample 1.0	0.721
The 80:20 ChatGPT XGBoost model had mean training macro F1 of 0.992 vs 0.721 validation, indicating overfitting risk; RF’s gap was smaller (0.809 vs 0.733). Claude’s verified selected settings were 70:30 RF: 200 trees, depth 4, leaf 4; 70:30 XGB: 100 trees, depth 4, rate 0.01; 80:20 RF: 200 trees, depth 4, leaf 4; 80:20 XGB: 100 trees, depth 2, rate 0.03. Full parameter sets and CV AUCs are recorded in its notebook. Neither workflow explicitly demonstrates full loss convergence.
Performance metrics
Macro F1 averages the F1 of both classes equally, making it suitable for the moderate imbalance. Positive recall measures correctly detected positive records; precision measures the reliability of positive predictions. Balanced accuracy averages class recall. ROC-AUC evaluates ranking across thresholds, and average precision (AP) summarises the precision–recall curve. Test predictions used the default 0.5 threshold; it was not tuned on the test set.


4. Performance comparison
Table 2. Held-out results from the executed ChatGPT and Claude workflows (bold row: highest macro F1). RF = Random Forest; XGB = XGBoost.
GenAI	Split	Model	Acc. %	Macro F1	Recall	AUC
ChatGPT	70:30	RF	75.32	0.734	0.691	0.833
Claude	70:30	RF	74.46	0.729	0.716	0.833
ChatGPT	70:30	XGB	73.59	0.693	0.519	0.834
Claude	70:30	XGB	73.59	0.655	0.358	0.826
ChatGPT	80:20	RF	78.57	0.773	0.778	0.858
Claude	80:20	RF	74.68	0.736	0.778	0.811
ChatGPT	80:20	XGB	77.92	0.746	0.593	0.859
Claude	80:20	XGB	75.32	0.744	0.796	0.806
Claude metrics are from the verified full-budget notebook run, with macro F1 computed from its predicted labels. The majority-only ChatGPT baseline had 64.94% accuracy, 0.394 macro F1 and zero positive recall.
ChatGPT Random Forest achieved the highest macro F1 (0.773). ChatGPT macro F1 increased by 0.038 for RF and 0.052 for XGB at 80:20; Claude’s changes were +0.007 and +0.089, respectively. The changes in AUC were -0.022 and -0.020 for Claude. Different test compositions mean a benefit from more training data cannot be isolated.

Figure 4. ROC and precision–recall curves for both ChatGPT splits.
ChatGPT XGB had marginally larger ROC-AUC and AP than RF in both splits (80:20 AP: 0.780 vs 0.758), yet lower positive recall. Better ranking does not guarantee better classifications at a fixed threshold.


5. Interpretation of predictions and feature importance

Figure 5. Actual vs predicted labels: ChatGPT test confusion matrices.
At 80:20, ChatGPT RF detected 42/54 positive records (12 false negatives), versus 32/54 for XGB (22 false negatives); RF had 21 false positives compared with XGB’s 12. Verified Claude matrices (TN, FP, FN, TP): 70:30 RF (114, 36, 23, 58) and XGB (141, 9, 52, 29); 80:20 RF (73, 27, 12, 42) and XGB (73, 27, 11, 43). Accuracy alone conceals this sensitivity–specificity trade-off.

Figure 6. Permutation importance (ChatGPT notebook Figure 9, 80:20).
Glucose had the largest permutation effect (RF 0.105; XGB 0.106); age and BMI also mattered. Missed positives had lower observed median glucose than true positives (RF: 111 vs 146 mg/dL; XGB: 124 vs 153 mg/dL). False positives had higher medians than true negatives, consistent with overlapping distributions, not a single-feature rule.
Claude likewise ranked glucose highly. Its ROC-AUC permutation scores cannot be compared numerically with ChatGPT’s macro-F1 importance; neither establishes causation.


6. Critical evaluation of ChatGPT and Claude
Table 3 compares the two supplied implementations. Model performance is descriptive because tuning objectives, indicators and test partitions differ.
Task	Comparative evidence	Preferred workflow
Data modification	Both retained 768 records; ChatGPT quantified repaired text values and included missingness indicators. Claude used a general parser and explicit range table.	ChatGPT for audit; tie on retention
EDA	ChatGPT used the common training subset and five figures. Claude used four figure groups and full-data Spearman correlation.	ChatGPT
Implementation	Claude searched a broader regularisation and weighting space. ChatGPT used smaller grid search with documented CV train–validation gaps.	Claude for search breadth
Model performance	ChatGPT led on macro F1 in 4 of four comparisons; Claude led in 0. The tuning objectives and holdouts differ.	ChatGPT on macro F1
Reproducibility	ChatGPT embeds the workbook; Claude needs the supplied file. Both full workflows executed after environment setup.	ChatGPT
Prompt efficiency and student reflection
The original ChatGPT request grouped data preparation, EDA, modelling and evaluation into four tasks. The user-reported Claude prompt listed eight requirements, explicitly requesting named metrics and target inspection. Both grouped related coding tasks efficiently. Later ChatGPT review focused on the report, but an ambiguous request led to an unwanted full-report rewrite; a subsequent approved prompt re-ran the existing workflow. These are genuine scope/verification iterations, not original coding prompts.
An important challenge was distinguishing valid zero counts from missing measurements. Another was reproducibility: Claude needed Jinja2 and the workbook at the correct path; compatibility setup enabled the full search to run. A fairer comparison would share splits, tuning budgets and objectives. The original Claude chat reply and follow-up turns are still required to verify complete prompt history.
Limitations and conclusion
Median imputation is practical but may reduce variation in heavily missing features. The small dataset, related split experiments, different tuning objectives and lack of external validation limit generalisability. Permutation importance is not causal. Calibration and subgroup fairness were not assessed; deployment without validation would be inappropriate. Both workflows supported the task; ChatGPT RF was preferred under macro F1, while Claude explored a broader tuning space. GenAI outputs should be checked against the workbook, actual runs and reproducible evidence; neither tool is universally better.
References
Coursework dataset: MLNN_assignment_data_2026A.xlsx, sheet Data. Executed ChatGPT and Claude notebooks. Scikit-learn documentation: https://scikit-learn.org/stable/ ; XGBoost documentation: https://xgboost.readthedocs.io/.
