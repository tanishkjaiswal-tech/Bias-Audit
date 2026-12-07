Project Overview
This project demonstrates how a machine learning model can produce biased predictions and how those biases can be measured and reduced.

A Logistic Regression classifier is trained using the Adult Census Income dataset to predict whether a person's income is greater than $50K. Gender (sex) is treated as a protected attribute, and the predicted income category is used as a proxy for a favorable hiring outcome (similar to being shortlisted).
Important: This dataset contains income information, not actual hiring decisions. It is used only as a proxy for demonstrating bias auditing techniques.

Objectives
- Build a machine learning classification model.
- Check whether the model gives different outcomes to men and women.
- Measure bias using fairness metrics.
- Apply bias-mitigation techniques.
- Compare model accuracy and fairness before and after mitigation.
- Use SHAP to explain an individual prediction.
Dataset
Dataset: Adult Census Income Dataset

The dataset is a public copy of the Adult Census dataset. The notebook loads it directly from:

https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv

Key columns used include:
- age
- workclass
- education-num
- marital-status
- occupation
- relationship
- race
- sex
- capital-gain
- capital-loss
- hours-per-week
- income (target)
The notebook takes a random sample of 20,000 rows to keep processing manageable.
Target and protected attribute
- Target: income — 1 represents income above $50K; 0 represents income of $50K or below.
- Protected attribute: sex — encoded as 1 for Male and 0 for Female.
- Privileged group: Male (sex = 1).
- Unprivileged group: Female (sex = 0).
Technologies and Libraries
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- AI Fairness 360 (AIF360)
- SHAP
Project Workflow
1. Import libraries
Import the required Python libraries for data processing, model training, fairness evaluation, visualization, and model explanation.
2. Load and explore the dataset
Load the Adult Census Income dataset and inspect its structure, columns, and statistical information.
3. Data preprocessing
- Replace ? values with missing values.
- Fill missing workclass and occupation values using their most frequent values (mode).
- Drop fnlwgt, education, and native-country.
- Select a random sample of 20,000 rows.
- Convert the income target and gender attribute into numerical values.
- Apply one-hot encoding to categorical features.
4. Train-test split and scaling
Split the data into training and testing sets using a 70:30 ratio. Scale the selected numerical features using StandardScaler.
5. Train the machine learning model
Train a Logistic Regression classifier and generate predictions on the test data.
6. Evaluate the original model
Evaluate the model using accuracy and a classification report.
7. Perform a fairness audit
Use AI Fairness 360 (AIF360) to calculate:
- Demographic Parity Difference (DPD): Measures the difference in favorable prediction rates between the unprivileged and privileged groups. A value closer to 0 indicates a smaller gap.
- Equalized Odds Difference (EOD): In this notebook, calculated as the larger absolute difference between the groups' true-positive rates and false-positive rates. A value closer to 0 indicates a smaller gap.
8. Apply bias mitigation techniques
A. Reweighing

Reweighing assigns weights to training examples so that the relationship between the protected group and the favorable outcome is adjusted. The Logistic Regression model is then retrained using these weights.

B. Equalized Odds Post-processing

This technique adjusts the original model's predictions to make the true-positive and false-positive rates more similar across groups. The adjustment is learned using training data and applied to test predictions.
9. Compare results
Compare the original model, the reweighing model, and the post-processing model using:
- Accuracy
- Demographic Parity Difference
- Equalized Odds Difference
A bar chart is also created to compare the fairness gaps.
10. Explain a prediction using SHAP
Use SHAP (SHapley Additive exPlanations) with a Linear Explainer to understand which features contribute to an individual prediction. The notebook selects a woman from the test set and displays a waterfall plot showing features that push the prediction higher or lower.
Results
The notebook reports the following comparison:
Model	Accuracy	Demographic Parity Difference	Equalized Odds Difference
Original	0.855	0.183	0.108
Reweighing	0.845	0.083	0.156
Equalized Odds Post-processing	0.828	0.092	0.036


Key observations
- The original model shows measurable differences between men and women.
- Reweighing reduces the demographic parity gap, but the equalized odds gap increases.
- Equalized Odds post-processing reduces the equalized odds gap and also reduces the demographic parity gap compared with the original model.
- Both mitigation methods reduce accuracy slightly compared with the original model.
- The SHAP explanation shows how different features contribute to an individual prediction. The notebook notes that sex contributes to the selected individual's prediction.
Note: These are the results recorded in the notebook. Exact results can vary if the dataset, sample, preprocessing, or model settings change.
How to Run the Project
1. Clone or download this repository.
2. Open the notebook Bias_Audit_Hiring_Algorithm(1).ipynb in Jupyter Notebook, JupyterLab, or Google Colab.
3. Install the required libraries. The notebook includes an AIF360 installation command. You may also need to install the other dependencies in your environment:
   pip install numpy pandas matplotlib scikit-learn shap aif360
4. Run the notebook cells in order.
5. Make sure you have an internet connection when loading the dataset from the provided URL.
Project Structure
Bias-Audit-Hiring-Algorithm/
│
├── Bias_Audit_Hiring_Algorithm(1).ipynb
└── README.md
Conclusion
This project demonstrates that a machine learning model can reflect bias present in its training data. Fairness metrics help identify differences in model outcomes, while techniques such as Reweighing and Equalized Odds Post-processing can reduce particular fairness gaps.

However, improving one fairness metric does not necessarily improve every other metric, and mitigation may affect accuracy. Therefore, fairness should be evaluated using appropriate metrics and real-world context.

Since the Adult Census Income dataset is only a proxy for hiring, this experiment should not be treated as evidence about a real recruitment system. A real hiring algorithm would require relevant hiring data, careful validation, and a thorough fairness audit. Protected attributes such as gender, and features that act as proxies for them, should be handled with particular care.
Author
Add your name, course, institution, and other project details here.
