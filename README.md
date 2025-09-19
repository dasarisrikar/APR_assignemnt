# Wine Type Classification using K-Nearest Neighbors (KNN)

This project demonstrates how to build and evaluate a K-Nearest Neighbors (KNN) classifier to predict the type of wine (e.g., Red, White, Rosé) based on its chemical and descriptive features.

## Project Overview

The primary goal is to preprocess a dataset of wine attributes, handle categorical and numerical data, and then use a validation set to find the optimal number of neighbors (K) for the KNN algorithm. The final model is then evaluated on an unseen test set to measure its real-world performance.

## Dataset

-   **Source:** `WineDataset.csv`
-   **Description:** The dataset contains various attributes of wines, including `Title`, `Price`, `Country`, `Region`, `Grape`, `ABV`, and `Type`.
-   **Target Variable:** `Type`

## Methodology

The project follows a standard machine learning workflow:

### 1. **Data Preprocessing**
-   **Loading Data:** The dataset is loaded from `WineDataset.csv`.
-   **Handling Duplicates:** Duplicate rows are removed to ensure data quality.
-   **Imputing Missing Values:** Missing numerical values are filled with the mean of their respective columns, while missing categorical values are filled with the most frequent value.
-   **Categorical Encoding:** All categorical features are converted into numerical format using `LabelEncoder`.

### 2. **Exploratory Data Analysis (EDA)**
-   The distribution of the target variable (`Type`) is visualized using a count plot to understand the balance of different wine types in the dataset.

### 3. **Model Training and Hyperparameter Tuning**
-   **Data Splitting:** The dataset is split into three parts: a **training set (60%)**, a **validation set (20%)**, and a **test set (20%)**.
    - The training set is used to fit the KNN model.
    - The validation set is used to tune the hyperparameter `K` (the number of neighbors).
    - The test set is held back for the final, unbiased evaluation.
-   **Hyperparameter Tuning:** The model is trained and evaluated on the validation set for several values of `K` (3, 5, 7, 9, 11). The `K` that yields the highest accuracy on the validation set is chosen as the optimal value.

### 4. **Model Evaluation**
-   The final model, configured with the optimal `K`, is trained on the combined training and validation data.
-   Its performance is then measured on the unseen test set using the following metrics:
    -   **Accuracy:** The overall percentage of correct predictions.
    -   **Confusion Matrix:** A table showing the performance of the classification model on the test data.
    -   **Classification Report:** A detailed report including precision, recall, and F1-score for each class.

## Results

-   **Optimal K:** The best performance on the validation set was achieved with **K = 11**.
-   **Final Test Accuracy:** The model achieved a final accuracy of approximately **57%** on the unseen test set.

The classification report shows that the model performs best at distinguishing between the most common classes, such as **Red** and **White** wines, but struggles with underrepresented classes due to the imbalanced nature of the dataset.

## How to Run the Code

1.  **Prerequisites:** Ensure you have Python and the following libraries installed:
    -   pandas
    -   scikit-learn
    -   matplotlib
    -   seaborn

    You can install them using pip:
    ```bash
    pip install pandas scikit-learn matplotlib seaborn
    ```

2.  **Dataset:** Make sure the `WineDataset.csv` file is in the same directory as the notebook.

3.  **Execution:** Run the cells in the `apr_knn.ipynb` notebook sequentially.

## Future Improvements
-   **Feature Engineering:** Create new features from existing ones to potentially improve model performance.
-   **Advanced Scaling:** Experiment with other scaling techniques like `MinMaxScaler`.
-   **Address Class Imbalance:** Use techniques like SMOTE (Synthetic Minority Over-sampling Technique) to handle the imbalanced class distribution and improve performance on rare wine types.
-   **Alternative Models:** Compare the performance of KNN with other classification algorithms like Logistic Regression, Decision Trees, or Random Forest.
