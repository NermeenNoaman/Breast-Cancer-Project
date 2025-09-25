# **Data Preprocessing**
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

data=pd.read_csv('/content/breast-cancer.csv')
df=pd.DataFrame(data)
df

"""## Exploring data"""

df.info()

df.describe()

"""## Checking for Nulls & Duplicates"""

df.isnull().sum()

df.duplicated().sum()

df['diagnosis'].value_counts()

df['diagnosis'].unique()

"""## Encoding the Target feature"""

from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()
df['diagnosis']=le.fit_transform(df['diagnosis'])
df

"""## Selecting the most correlated features"""

corr=df.corr()
plt.figure(figsize=(20,18))
sns.heatmap(corr,annot=True,cmap='rocket')
plt.show()

corr_df=pd.DataFrame(corr)
corr_df

new_df = df[['radius_mean', 'perimeter_mean', 'area_mean', 'concavity_mean',
        'concave points_mean', 'radius_worst', 'perimeter_worst',
        'area_worst', 'concave points_worst','diagnosis']]
new_df

"""## EDA"""

# List of features to plot
features = [
    'radius_mean', 'perimeter_mean', 'area_mean',
    'concavity_mean', 'concave points_mean',
    'radius_worst', 'perimeter_worst', 'area_worst',
    'concave points_worst'
]

"""### **Box Plot**
* Purpose: Visualize the spread and outliers in data grouped by a category

* Insight Gained:

  - Detect outliers

  - See differences between classes

"""

plt.figure(figsize=(15, 20))

for i, feature in enumerate(features):
    plt.subplot(5, 2, i + 1)
    sns.boxplot(x='diagnosis', y=feature, data=new_df)
    plt.title(feature)
    plt.xlabel('Diagnosis')
    plt.ylabel(feature)

plt.tight_layout()
plt.show()

"""###  **Pair Plot**
* Purpose: Grid of scatter plots for multiple feature pairs

* Insight Gained:

  - The features doesn't have a large overlapping area with the target ,so it will be suitable to apply classification on this features
"""

plt.figure(figsize=(10,10))
sns.pairplot(new_df,hue='diagnosis',diag_kind='kde')
plt.show()

"""### **Histogram**
* Purpose: Show the distribution of a numeric feature (e.g., radius_mean)

* Insight Gained:
  - Most of features are normally distributed and  some are skewed
  - We will use standardization to scale the data
"""

# histogram eith kde for each column
plt.figure(figsize=(15,20))

for i, feature in enumerate(features):
    plt.subplot(5, 2, i + 1)  # Adjust the grid for 5 rows and 2 columns
    sns.histplot(data=new_df, x=feature, kde=True)  # Plot histogram with KDE
    plt.title(feature)  # Set the title of the subplot
    plt.xlabel(feature)  # Set the x-axis label
    plt.ylabel('Frequency')  # Set the y-axis label

# Adjust layout to prevent overlap
plt.tight_layout()

plt.show()

"""###  **Correlation Heatmap**
* Purpose: Visualize correlation coefficients between all numeric features

* Insight Gained:

  - Detect highly correlated features (e.g., multicollinearity)

  - Decide if you need feature selection or dimensionality reduction
"""

sns.heatmap(new_df.corr(),annot=True,cmap='rocket')
plt.show()

"""### **Violin Plot**
* Purpose: Combine box plot with kernel density to show full distribution

* Insight Gained:

  - The two classes approximatly doesn't overlap in most features


"""

# violin for all columns
plt.figure(figsize=(15,20))

for i, feature in enumerate(features):
    plt.subplot(5, 2, i + 1)  # Adjust the grid for 5 rows and 2 columns
    sns.violinplot(data=new_df, x='diagnosis', y=feature)  # Plot violin plot
    plt.title(feature)  # Set the title of the subplot
    plt.xlabel('Diagnosis')  # Set the x-axis label
    plt.ylabel(feature)  # Set the y-axis label

# Adjust layout to prevent overlap
plt.tight_layout()

plt.show()

"""## Outliers

In natural cases , the outliers will not be removed as it represents a actual medical cases but here we are training SVM & NN  which are senstive to outliers
"""

# removing outliers with IQR
Q1 = new_df.quantile(0.25)
Q3 = new_df.quantile(0.75)
IQR = Q3 - Q1

new_df[((new_df < (Q1 - 1.5 * IQR)) |(new_df > (Q3 + 1.5 * IQR))).any(axis=1)].count()

new_df = new_df[~((new_df < (Q1 - 1.5 * IQR)) |(new_df > (Q3 + 1.5 * IQR))).any(axis=1)]
new_df

"""## Data Splitting"""

X = new_df.drop('diagnosis', axis=1)
y = new_df['diagnosis']

# Data Splitting 70% Train , 30% Test

X_train , X_test , y_train , y_test = train_test_split(X,y,test_size=0.3,random_state=42)

"""## Data Standardization"""

from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()

X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

"""# **SVM**

Your data are: X_trian_scaled , X_test_scaled , y_train , y_test
"""

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import numpy as np

"""**====linear====**"""

svm_linear = SVC(kernel='linear',gamma="auto",C=0.1)

"""

1.   "kernel" :kernel method are a class of algorithms for pattern analysis.
2.   "gamma parameter":"auto"Use 1/number of features" as the value for gamma.


3.   "C":determines penalty or how many samples are allowed to be placed in different classes


"""

svm_linear.fit(X_train_scaled, y_train)

y_pred_linear = svm_linear.predict(X_test_scaled)
acc_linear = accuracy_score(y_test, y_pred_linear)
cm_linear = confusion_matrix(y_test, y_pred_linear)
print("Linear Kernel Accuracy:", acc_linear)
print("Confusion Matrix (Linear):\n", cm_linear)

print(classification_report(y_test,y_pred_linear))

"""The classification report shows how well the model performed:
 - Class 0 (B) has high precision (0.90) and very high recall (0.97), meaning it's very good at finding all actual class 0 cases.
- Class 1 (M) has even better precision (0.95) but lower recall (0.84), so it predicts class 1 accurately but misses some true cases.
 - The overall accuracy of the model is 92%.

---------------------------------

**=======Polynomial========**
"""

svm_poly = SVC(kernel='poly',gamma="scale",C=1)
svm_poly.fit(X_train_scaled, y_train)

y_pred_poly = svm_poly.predict(X_test_scaled)
acc_poly = accuracy_score(y_test, y_pred_poly)
cm_poly = confusion_matrix(y_test, y_pred_poly)

print("Polynomial Kernel Accuracy:", acc_poly)
print("Confusion Matrix (Poly):\n", cm_poly)

print(classification_report(y_test,y_pred_poly))

"""-----------------------

**=======rbf (Radial Basis Function)=========**

Nonlinear data separation: Transforms data into a space where linear separation boundaries can be drawn.

trying to make the data linear
"""

svm_rbf = SVC(kernel='rbf',gamma='scale', C=1)
svm_rbf.fit(X_train_scaled, y_train)

y_pred_rbf = svm_rbf.predict(X_test_scaled)
acc_rbf = accuracy_score(y_test, y_pred_rbf)
cm_rbf = confusion_matrix(y_test, y_pred_rbf)

print("RBF Kernel Accuracy:", acc_rbf)
print("Confusion Matrix (RBF):\n", cm_rbf)

print(classification_report(y_test,y_pred_linear))

print("Accuracy Report:")
print("Linear Kernel:", acc_linear)
print("Polynomial Kernel:", acc_poly)
print("RBF Kernel:", acc_rbf)

"""# **Neural Network**

Your data are: X_trian_scaled , X_test_scaled , y_train , y_test
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np

# One-hot encode the target
y_train_cat = to_categorical(y_train)
y_test_cat = to_categorical(y_test)
n_classes = y_train_cat.shape[1]

# Try different activation functions
for activation in ['relu', 'sigmoid']:
    print(f"\n--- Training Neural Network with {activation.upper()} activation ---")

    # Build the model
    model = Sequential()
    model.add(Dense(16, input_dim=X_train.shape[1], activation=activation))  # Hidden layer
    model.add(Dense(n_classes, activation='softmax'))  # Output layer

    # Compile the model
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    # Train the model
    history = model.fit(X_train, y_train_cat, epochs=50, batch_size=8, validation_split=0.2, verbose=0)

    # Evaluate the model
    loss, accuracy = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"Test Accuracy: {accuracy:.2f}")

    # Confusion matrix and classification report
    y_pred = np.argmax(model.predict(X_test), axis=1)
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))

    # Plot loss curve
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(f'Loss Curve - Activation: {activation}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()

"""# **Comparison Between SVM & NN**"""

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, roc_curve, auc
import matplotlib.pyplot as plt
import pandas as pd

# Replace these with your actual variables
# y_test, y_pred_svm, y_score_svm, y_pred_nn, y_score_nn
# ROC curve
fpr_svm, tpr_svm, _ = roc_curve(y_test, y_pred_linear)
fpr_nn, tpr_nn, _ = roc_curve(y_test, y_pred)
auc_svm = auc(fpr_svm, tpr_svm)
auc_nn = auc(fpr_nn, tpr_nn)

# Plot ROC curves
plt.figure(figsize=(8, 6))
plt.plot(fpr_svm, tpr_svm, label=f'SVM (AUC = {auc_svm:.2f})')
plt.plot(fpr_nn, tpr_nn, label=f'Neural Network (AUC = {auc_nn:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend()
plt.grid()
plt.show()

# Performance metrics
metrics = {
    'Model': ['SVM', 'Neural Network'],
    'Accuracy': [accuracy_score(y_test, y_pred_linear), accuracy_score(y_test, y_pred)],
    'Precision': [precision_score(y_test, y_pred_linear), precision_score(y_test, y_pred)],
    'Recall': [recall_score(y_test, y_pred_linear), recall_score(y_test, y_pred)],
    'F1-Score': [f1_score(y_test, y_pred_linear), f1_score(y_test, y_pred)],
    'AUC': [auc_svm, auc_nn]
}

results_df = pd.DataFrame(metrics)
results_df

"""###  Model Comparison and Analysis

In this section, we compare the performance of the Support Vector Machine (SVM) and the Neural Network (NN) models on the test dataset using five key evaluation metrics: **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **AUC (Area Under the ROC Curve)**.

| Model           | Accuracy | Precision | Recall  | F1-Score | AUC     |
|-----------------|----------|-----------|---------|----------|---------|
| SVM             | 0.930    | 0.965     | 0.859   | 0.909    | 0.919   |
| Neural Network  | 0.873    | 0.940     | 0.734   | 0.824    | 0.851   |

####  Performance Insights:

- **SVM outperformed the Neural Network** across all evaluation metrics. It had higher accuracy, precision, recall, F1-score, and AUC, indicating that it was more effective overall at distinguishing between malignant and benign tumors.
- The **SVM model achieved 93.0% accuracy**, compared to **87.3% for the Neural Network**, showing better generalization on the test set.
- **Precision and Recall** were both higher for SVM, which is important in medical diagnosis where false negatives (missed malignant cases) are especially dangerous.

###  Overfitting/Underfitting Analysis

- The **SVM model shows strong performance** without signs of overfitting. Its high recall and AUC indicate that it generalizes well to unseen data.
- The **Neural Network model, while decent, underperforms slightly**, especially in recall (75.0%). This may be due to a simpler architecture or inadequate training (e.g., too few epochs or small hidden layer).
- There’s **no major overfitting** observed, but the gap in performance suggests the NN could be underfitting the data.

###  Suggested Improvements

- **For Neural Network**:
  - Use a **deeper architecture** (more hidden layers or neurons).
  - Train for more epochs or apply **early stopping** to prevent overfitting.
  - Experiment with **dropout layers** or **batch normalization** for regularization.
  - Tune hyperparameters like learning rate, batch size, and activation functions.

- **For SVM**:
  - Try using **GridSearchCV** to further tune `C`, `gamma`, and kernel.
  - Analyze support vectors to reduce model complexity without accuracy loss.

Overall, both models perform well, but SVM is more robust and accurate for this dataset.

"""
