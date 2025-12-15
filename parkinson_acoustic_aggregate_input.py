# Oguzhan Memis -  November 2025

#%% Information about the dataset
"""

"Parkinson Dataset with replicated acoustic features" 


DATASET INFO:

----3 voice recording repetitions for each one of the 80 subjects (40 of them with Parkinson's Disease).
-----Phonation of /a/ is captured 3 times from each subject, and their sounds are converted into features by a software.
------So the features are extracted from multiple consecutive voice recordings from the same subject.
-------Consider that each 240 (80x3) row can not be used independently. Aggregation of inputs should be employed.




DATASET SOURCE:

https://archive.ics.uci.edu/dataset/489/parkinson+dataset+with+replicated+acoustic+features 

Naranjo et al. (2016) http://dx.doi.org/10.1016/j.eswa.2015.10.034     

"""



"""
Data columns (48 columns - 240 rows):
    
 #   Column      Non-Null Count  Dtype  
---  ------      --------------  -----  
 0   ID          240 non-null    object 
 1   Recording   240 non-null    int64  
 2   Status      240 non-null    int64  
 3   Gender      240 non-null    int64  
 4   Jitter_rel  240 non-null    float64
 5   Jitter_abs  240 non-null    float64
 6   Jitter_RAP  240 non-null    float64
 7   Jitter_PPQ  240 non-null    float64
 8   Shim_loc    240 non-null    float64
 9   Shim_dB     240 non-null    float64
 10  Shim_APQ3   240 non-null    float64
 11  Shim_APQ5   240 non-null    float64
 12  Shi_APQ11   240 non-null    float64
 13  HNR05       240 non-null    float64
 14  HNR15       240 non-null    float64
 15  HNR25       240 non-null    float64
 16  HNR35       240 non-null    float64
 17  HNR38       240 non-null    float64
 18  RPDE        240 non-null    float64
 19  DFA         240 non-null    float64
 20  PPE         240 non-null    float64
 21  GNE         240 non-null    float64
 22  MFCC0       240 non-null    float64
 23  MFCC1       240 non-null    float64
 24  MFCC2       240 non-null    float64
 25  MFCC3       240 non-null    float64
 26  MFCC4       240 non-null    float64
 27  MFCC5       240 non-null    float64
 28  MFCC6       240 non-null    float64
 29  MFCC7       240 non-null    float64
 30  MFCC8       240 non-null    float64
 31  MFCC9       240 non-null    float64
 32  MFCC10      240 non-null    float64
 33  MFCC11      240 non-null    float64
 34  MFCC12      240 non-null    float64
 35  Delta0      240 non-null    float64
 36  Delta1      240 non-null    float64
 37  Delta2      240 non-null    float64
 38  Delta3      240 non-null    float64
 39  Delta4      240 non-null    float64
 40  Delta5      240 non-null    float64
 41  Delta6      240 non-null    float64
 42  Delta7      240 non-null    float64
 43  Delta8      240 non-null    float64
 44  Delta9      240 non-null    float64
 45  Delta10     240 non-null    float64
 46  Delta11     240 non-null    float64
 47  Delta12     240 non-null    float64
 
 
Here, "ID" and "Recording" indicate the subjects and related instance number (1,2,3)

"Status" is the label column, 0=Healthy; 1=PD

"Gender" information (of course binary)

others represent the 44 features derived by sound signal.

"""



#%% 1) Import and overview


import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt



myframe = pd.read_csv("ReplicatedAcousticFeatures-ParkinsonDatabase.csv")



myframe.head()               #to observe the first 5 rows

myframe.info()               #for a detailed analysis of data columns, including data type and Non-Null Count
 
myframe.describe()           #to observe general statistics of the original data

stats = myframe.describe()   #these stats are assigned to a variable for a clear view

myframe.nunique()            #to see how many distinct values a feature took, in the columns




#%% 2) EDA: Further observations



# Columns that contain numerical features/variables can be extracted for statistical analysis

numeric_data = myframe.select_dtypes(include=['float64', 'int64'])

numeric_data = numeric_data.drop(numeric_data.columns[[0, 1, 2]], axis=1)  #deleting columns by index, to just select 44 numerical columns


healthy = numeric_data.iloc[0:120]  # end index is exclusive (not includes 120th)

parkinsons = numeric_data.iloc[120:240]





# 2.1) Summary statistics

stats0 = healthy.describe()
stats0 = stats0.drop(index='count') # the count information is redundant after now

plt.figure(figsize=(30, 15))

sns.heatmap(stats0, annot=True, cmap='Purples', cbar=True, vmin=0, vmax=130)
plt.title('Summary statistics of healthy class')
plt.xlabel('Statistics')
plt.ylabel('Features')



stats1 = parkinsons.describe()
stats1 = stats1.drop(index='count')

plt.figure(figsize=(30, 15))

sns.heatmap(stats1, annot=True, cmap='Purples', cbar=True, vmin=0, vmax=130)
plt.title('Summary statistics of PD class')
plt.xlabel('Statistics')
plt.ylabel('Features')





# 2.2) Correlation matrices to observe dependencies among the features, which columns are similar


correlations0= healthy.corr() 
plt.figure(figsize=(32, 32))
sns.heatmap(correlations0, annot= True, cmap="Purples", vmin=-0.7, vmax=1)
plt.title("Correlation matrix of healthy class")


correlations1= parkinsons.corr() 
plt.figure(figsize=(32, 32))
sns.heatmap(correlations1, annot= True, cmap="Purples", vmin=-0.7, vmax=1)
plt.title("Correlation matrix of PD class")




# 2.3) Boxplots to see the ranges and outliers

plt.figure(figsize=(30, 15))
healthy.boxplot()
plt.title("Boxplots of healthy class")
plt.xlabel("Features")
plt.ylabel("Value")
plt.ylim(0,130)


plt.figure(figsize=(30, 15))
parkinsons.boxplot()
plt.title("Boxplots of PD class")
plt.xlabel("Features")
plt.ylabel("Value")
plt.ylim(0,130)



#%% 3) Pre-processing / Dataset preparation



# 3.1) Aggregating the inputs


"""
Aggregation of inputs, is the process of combining multiple measurements 
from the same subject into a single representative value.

Without aggregation, randomly splitting all recordings into training and testing sets
will cause the data leakage. 

Each repetition from the same sample can go either in training and test sets.
Data of same subject appears in both training and testing sets.
So the model will learn the data characteristics of the test set, unintentionally.
"""


aggregated = myframe.groupby('ID').mean().reset_index() 
# first groups the data by ID values, then calculates the mean, then converts back to a regular column

numeric_aggregated = aggregated.select_dtypes(include=['float64', 'int64'])




# 3.2) Split the target column (class information) and the attributes

dataset = numeric_aggregated.to_numpy()  # converted into NumPy array for easier computation


x= np.delete(dataset, [0, 1, 2] , axis=1) # delete the columns (axis=1) Recording number, Status and Gender
y= dataset[:,1]





# 3.2) Train-test splitting 

"""
When scale of the features (attributes, or the values) differs too much from each other, 
normalization can be applied by simply transform the data to make their scale equal.

It prevents the larger scale features being over-emphasized, 
thus affecting the model results in excessive way.

2 of most frequently used normalization methods:
    
    Z-score normalization: Uses mean (μ) and standard deviation (σ) from the data
    Min-max normalization: Uses minimum and maximum values from the data


However, this can lead "information leakage" when applied without train-test splitting.

If you normalize before splitting, you calculate statistics (mean, std, min, max) 
using the entire dataset (including test data).
When you normalize the training data, it's also influenced by the test set statistics.
This can make the resultant metrics become unrealistically high.
"""


from sklearn.model_selection import train_test_split



x_train, x_test, y_train, y_test = train_test_split(
    x, y, 
    test_size=0.25,      # 25% for testing
    random_state=42,    # "seed" of pseudo-random number generator for reproducibility
    stratify=y          #  ensure same class distributions in sets
)

# Key characteristic of PRNGs (pseudo-random number generators) is that they are deterministic, 
# meaning if you start from the same initial value (the seed), you will always generate the same sequence of numbers.




# 3.3) Min-max normalization


from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()  

scaler.fit(x_train)   # construct the function to the scale features into [0, 1] range

x_train_normalized = scaler.transform(x_train)

x_test_normalized = scaler.transform(x_test)
# In the real-life deployment case, you won't have the test statistics. 
# To simulate this scenario, we can use traiaing statistics to normalize the test data.




#%% 4) All classifiers at once 


from sklearn.metrics import accuracy_score
from sklearn.utils import all_estimators



# Get all classifier models with general hyperparameters from Scikit-learn
classifier_estimators = all_estimators(type_filter="classifier")  


classifier_objects = []  # to store initialized classifier instances

for classifier_name, Classifier in classifier_estimators:  
    print(f"Initializing {classifier_name}")  
    try:
        classifier_instance = Classifier()  # generate an instance of the classifier
        classifier_objects.append(classifier_instance)  # add the instance to the list
    except Exception as initialization_error:
        print(f"Error initializing {classifier_name}: {str(initialization_error)}")  



evaluation_metrics = []

# Loop through each classifier instance for training and evaluation
for classifier in classifier_objects:
    classifier_name = classifier.__class__.__name__  
    print(f"Training and evaluating {classifier_name}")  
    try:
        classifier.fit(x_train_normalized, y_train)  
        
        y_predicted = classifier.predict(x_test_normalized) 
        
        evaluation_metrics.append((
            classifier_name,
            accuracy_score(y_test, y_predicted),  
        ))
    except Exception as evaluation_error:
        print(f"Error with {classifier_name}: {str(evaluation_error)}")  
        evaluation_metrics.append((classifier_name, -1))  # Append error with -1 


results_dataframe = pd.DataFrame(evaluation_metrics, columns=["Classifier Model", "Accuracy"])
results_dataframe = results_dataframe.sort_values("Accuracy", ascending=False)  # Sort results by accuracy
print(results_dataframe)  





#%% 5.1) Decision Tree with gridsearchCV


from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, matthews_corrcoef, balanced_accuracy_score



# Define the parameter grid for Decision Tree
param_grid = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [None, 10, 20, 30, 40, 50, 100, 200],
    'min_samples_split': [2, 5, 10, 20, 30],
    'min_samples_leaf': [1, 2, 4, 8, 10]
}


model = DecisionTreeClassifier()

grid_search = GridSearchCV(model, param_grid, cv=10, n_jobs=-1, verbose=0, scoring='accuracy')

grid_search.fit(x_train_normalized, y_train)



# Get the best parameters and score
best_params = grid_search.best_params_
best_score = grid_search.best_score_

print(f"Best Parameters: {best_params}")
print(f"Best Cross-Validation Score (Training Accuracy): {best_score}")


best_model = grid_search.best_estimator_


y_predicted2 = best_model.predict(x_test_normalized)



# Calculate the metrics for the final evaluation

print("\nTest Data Metrics")
accuracy = accuracy_score(y_test, y_predicted2)  
f1 = f1_score(y_test, y_predicted2, average='weighted')
recall = recall_score(y_test, y_predicted2, average='weighted')
precision = precision_score(y_test, y_predicted2, average='weighted')  
specificity = recall_score(y_test, y_predicted2, pos_label=0)  # specificity for the negative class
balanced_accuracy = balanced_accuracy_score(y_test, y_predicted2)
mcc = matthews_corrcoef(y_test, y_predicted2)


print(f"Test Accuracy: {accuracy * 100:.2f}%")  
print(f"Test F1 Score: {f1 * 100:.2f}%")
print(f"Test Recall: {recall * 100:.2f}%")
print(f"Test Precision: {precision * 100:.2f}%")
print(f"Test Specificity: {specificity * 100:.2f}%")
print(f"Test Balanced Accuracy: {balanced_accuracy * 100:.2f}%")
print(f"Test MCC: {mcc:.2f}")


# Confusion Matrix Visualization
cm_test = confusion_matrix(y_test, y_predicted2)  
print("\nConfusion Matrix (Unseen Data):")
print(cm_test)

plt.figure(figsize=(8, 6))
sns.heatmap(cm_test, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted label')
plt.ylabel('True label')
plt.title('Confusion Matrix - Test Data')
plt.show()



#%% 5.2)Naive Bayes with gridsearchCV



from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, matthews_corrcoef, balanced_accuracy_score

# Define the parameter grid for Naive Bayes
param_grid = {
    'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
}

model = GaussianNB()

grid_search = GridSearchCV(model, param_grid, cv=10, n_jobs=-1, verbose=0, scoring='accuracy')

grid_search.fit(x_train_normalized, y_train)

# Get the best parameters and score
best_params = grid_search.best_params_
best_score = grid_search.best_score_

print(f"Best Parameters: {best_params}")
print(f"Best Cross-Validation Score (Training Accuracy): {best_score}")

best_model = grid_search.best_estimator_

y_predicted2 = best_model.predict(x_test_normalized)

# Calculate the metrics for the final evaluation

print("\nTest Data Metrics")
accuracy = accuracy_score(y_test, y_predicted2)  
f1 = f1_score(y_test, y_predicted2, average='weighted')
recall = recall_score(y_test, y_predicted2, average='weighted')
precision = precision_score(y_test, y_predicted2, average='weighted')  
specificity = recall_score(y_test, y_predicted2, pos_label=0)  # specificity for the negative class
balanced_accuracy = balanced_accuracy_score(y_test, y_predicted2)
mcc = matthews_corrcoef(y_test, y_predicted2)

print(f"Test Accuracy: {accuracy * 100:.2f}%")  
print(f"Test F1 Score: {f1 * 100:.2f}%")
print(f"Test Recall: {recall * 100:.2f}%")
print(f"Test Precision: {precision * 100:.2f}%")
print(f"Test Specificity: {specificity * 100:.2f}%")
print(f"Test Balanced Accuracy: {balanced_accuracy * 100:.2f}%")
print(f"Test MCC: {mcc:.2f}")

# Confusion Matrix Visualization
cm_test = confusion_matrix(y_test, y_predicted2)  
print("\nConfusion Matrix (Unseen Data):")
print(cm_test)

plt.figure(figsize=(8, 6))
sns.heatmap(cm_test, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted label')
plt.ylabel('True label')
plt.title('Confusion Matrix - Test Data')
plt.show()






#%% 5.3)Discriminant analysis (LDA) with gridsearchCV



from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, matthews_corrcoef, balanced_accuracy_score

# Define the parameter grid for Discriminant Analysis
# Note: 'svd' solver doesn't support shrinkage, so we use conditional parameters
param_grid = [
    # SVD solver (no shrinkage allowed)
    {'solver': ['svd']},
    # LSQR and Eigen solvers (shrinkage allowed)
    {'solver': ['lsqr', 'eigen'], 'shrinkage': [None, 'auto', 0.1, 0.3, 0.5, 0.7, 0.9]}
]

model = LinearDiscriminantAnalysis()

grid_search = GridSearchCV(model, param_grid, cv=10, n_jobs=-1, verbose=0, scoring='accuracy')

grid_search.fit(x_train_normalized, y_train)

# Get the best parameters and score
best_params = grid_search.best_params_
best_score = grid_search.best_score_

print(f"Best Parameters: {best_params}")
print(f"Best Cross-Validation Score (Training Accuracy): {best_score}")

best_model = grid_search.best_estimator_

y_predicted2 = best_model.predict(x_test_normalized)

# Calculate the metrics for the final evaluation

print("\nTest Data Metrics")
accuracy = accuracy_score(y_test, y_predicted2)  
f1 = f1_score(y_test, y_predicted2, average='weighted')
recall = recall_score(y_test, y_predicted2, average='weighted')
precision = precision_score(y_test, y_predicted2, average='weighted')  
specificity = recall_score(y_test, y_predicted2, pos_label=0)  # specificity for the negative class
balanced_accuracy = balanced_accuracy_score(y_test, y_predicted2)
mcc = matthews_corrcoef(y_test, y_predicted2)

print(f"Test Accuracy: {accuracy * 100:.2f}%")  
print(f"Test F1 Score: {f1 * 100:.2f}%")
print(f"Test Recall: {recall * 100:.2f}%")
print(f"Test Precision: {precision * 100:.2f}%")
print(f"Test Specificity: {specificity * 100:.2f}%")
print(f"Test Balanced Accuracy: {balanced_accuracy * 100:.2f}%")
print(f"Test MCC: {mcc:.2f}")

# Confusion Matrix Visualization
cm_test = confusion_matrix(y_test, y_predicted2)  
print("\nConfusion Matrix (Unseen Data):")
print(cm_test)

plt.figure(figsize=(8, 6))
sns.heatmap(cm_test, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted label')
plt.ylabel('True label')
plt.title('Confusion Matrix - Test Data')
plt.show()




#%% 5.4)Logistic regression with gridsearchCV


from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, matthews_corrcoef, balanced_accuracy_score



# Define the parameter grid for Logistic Regression
# Focus on lbfgs and liblinear (faster and more reliable for small datasets)
param_grid = [
    # lbfgs solver: supports l2 only
    {'solver': ['lbfgs'], 'penalty': ['l2'], 'C': [0.001, 0.01, 0.1, 1, 10, 100], 'max_iter': [200, 500, 1000]},
    
    # liblinear solver: supports l1 and l2
    {'solver': ['liblinear'], 'penalty': ['l1', 'l2'], 'C': [0.001, 0.01, 0.1, 1, 10, 100], 'max_iter': [200, 500, 1000]}
]

model = LogisticRegression()

grid_search = GridSearchCV(model, param_grid, cv=10, n_jobs=-1, verbose=0, scoring='accuracy')

grid_search.fit(x_train_normalized, y_train)

# Get the best parameters and score
best_params = grid_search.best_params_
best_score = grid_search.best_score_

print(f"Best Parameters: {best_params}")
print(f"Best Cross-Validation Score (Training Accuracy): {best_score}")

best_model = grid_search.best_estimator_

y_predicted2 = best_model.predict(x_test_normalized)

# Calculate the metrics for the final evaluation

print("\nTest Data Metrics")
accuracy = accuracy_score(y_test, y_predicted2)  
f1 = f1_score(y_test, y_predicted2, average='weighted')
recall = recall_score(y_test, y_predicted2, average='weighted')
precision = precision_score(y_test, y_predicted2, average='weighted')  
specificity = recall_score(y_test, y_predicted2, pos_label=0)  # specificity for the negative class
balanced_accuracy = balanced_accuracy_score(y_test, y_predicted2)
mcc = matthews_corrcoef(y_test, y_predicted2)

print(f"Test Accuracy: {accuracy * 100:.2f}%")  
print(f"Test F1 Score: {f1 * 100:.2f}%")
print(f"Test Recall: {recall * 100:.2f}%")
print(f"Test Precision: {precision * 100:.2f}%")
print(f"Test Specificity: {specificity * 100:.2f}%")
print(f"Test Balanced Accuracy: {balanced_accuracy * 100:.2f}%")
print(f"Test MCC: {mcc:.2f}")

# Confusion Matrix Visualization
cm_test = confusion_matrix(y_test, y_predicted2)  
print("\nConfusion Matrix (Unseen Data):")
print(cm_test)

plt.figure(figsize=(8, 6))
sns.heatmap(cm_test, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted label')
plt.ylabel('True label')
plt.title('Confusion Matrix - Test Data')
plt.show()




#%% 5.5)SVM with gridsearchCV



from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, matthews_corrcoef, balanced_accuracy_score



# Define the parameter grid for SVM
param_grid = {
    'C': [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5, 0.6, 1, 2, 5, 10],
    'kernel': ['linear', 'rbf', 'sigmoid'],
    'gamma': ['scale', 'auto', 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1, 2, 5]
}

"""
Low C (0.01-0.3): Strong regularization

High C (5-10): Weak regularization
"""

model = SVC()

grid_search = GridSearchCV(model, param_grid, cv=10, n_jobs=-1, verbose=0, scoring='accuracy')

grid_search.fit(x_train_normalized, y_train)

# Get the best parameters and score
best_params = grid_search.best_params_
best_score = grid_search.best_score_

print(f"Best Parameters: {best_params}")
print(f"Best Cross-Validation Score (Training Accuracy): {best_score}")

best_model = grid_search.best_estimator_

y_predicted2 = best_model.predict(x_test_normalized)

# Calculate the metrics for the final evaluation

print("\nTest Data Metrics")
accuracy = accuracy_score(y_test, y_predicted2)  
f1 = f1_score(y_test, y_predicted2, average='weighted')
recall = recall_score(y_test, y_predicted2, average='weighted')
precision = precision_score(y_test, y_predicted2, average='weighted')  
specificity = recall_score(y_test, y_predicted2, pos_label=0)  # specificity for the negative class
balanced_accuracy = balanced_accuracy_score(y_test, y_predicted2)
mcc = matthews_corrcoef(y_test, y_predicted2)

print(f"Test Accuracy: {accuracy * 100:.2f}%")  
print(f"Test F1 Score: {f1 * 100:.2f}%")
print(f"Test Recall: {recall * 100:.2f}%")
print(f"Test Precision: {precision * 100:.2f}%")
print(f"Test Specificity: {specificity * 100:.2f}%")
print(f"Test Balanced Accuracy: {balanced_accuracy * 100:.2f}%")
print(f"Test MCC: {mcc:.2f}")

# Confusion Matrix Visualization
cm_test = confusion_matrix(y_test, y_predicted2)  
print("\nConfusion Matrix (Unseen Data):")
print(cm_test)

plt.figure(figsize=(8, 6))
sns.heatmap(cm_test, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted label')
plt.ylabel('True label')
plt.title('Confusion Matrix - Test Data')
plt.show()




#%% 5.6) KNN with gridsearchCV



from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, matthews_corrcoef, balanced_accuracy_score

# Define the parameter grid for KNN - using only 'brute' to avoid threadpoolctl issues
param_grid = {
    'n_neighbors': [3, 4,  5, 6, 7, 8, 9, 10],  # Number of neighbors to use
    'weights': ['uniform', 'distance'],  # Weight function used in prediction
    'algorithm': ['auto', 'ball_tree', 'kd_tree'],  # Algorithm used to compute the nearest neighbors
    'metric': ['euclidean', 'manhattan', 'minkowski'],  # Distance metric to use
}



model = KNeighborsClassifier()

grid_search = GridSearchCV(model, param_grid, cv=10, n_jobs=1, verbose=0, scoring='accuracy')

grid_search.fit(x_train_normalized, y_train)

# Get the best parameters and score
best_params = grid_search.best_params_
best_score = grid_search.best_score_

print(f"Best Parameters: {best_params}")
print(f"Best Cross-Validation Score (Training Accuracy): {best_score}")

best_model = grid_search.best_estimator_

y_predicted2 = best_model.predict(x_test_normalized)

# Calculate the metrics for the final evaluation

print("\nTest Data Metrics")
accuracy = accuracy_score(y_test, y_predicted2)  
f1 = f1_score(y_test, y_predicted2, average='weighted')
recall = recall_score(y_test, y_predicted2, average='weighted')
precision = precision_score(y_test, y_predicted2, average='weighted')  
specificity = recall_score(y_test, y_predicted2, pos_label=0)  # specificity for the negative class
balanced_accuracy = balanced_accuracy_score(y_test, y_predicted2)
mcc = matthews_corrcoef(y_test, y_predicted2)

print(f"Test Accuracy: {accuracy * 100:.2f}%")  
print(f"Test F1 Score: {f1 * 100:.2f}%")
print(f"Test Recall: {recall * 100:.2f}%")
print(f"Test Precision: {precision * 100:.2f}%")
print(f"Test Specificity: {specificity * 100:.2f}%")
print(f"Test Balanced Accuracy: {balanced_accuracy * 100:.2f}%")
print(f"Test MCC: {mcc:.2f}")

# Confusion Matrix Visualization
cm_test = confusion_matrix(y_test, y_predicted2)  
print("\nConfusion Matrix (Unseen Data):")
print(cm_test)

plt.figure(figsize=(8, 6))
sns.heatmap(cm_test, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted label')
plt.ylabel('True label')
plt.title('Confusion Matrix - Test Data')
plt.show()






#%% 6) Results of the models

"""
DECISION TREE
Best Parameters: {'criterion': 'entropy', 'max_depth': 40, 'min_samples_leaf': 1, 'min_samples_split': 10}
Best Cross-Validation Score (Training Accuracy): 0.8666666666666668

Test Data Metrics
Test Accuracy: 75.00%
Test F1 Score: 74.94%
Test Recall: 75.00%
Test Precision: 75.25%
Test Specificity: 70.00%
Test Balanced Accuracy: 75.00%
Test MCC: 0.50

Confusion Matrix (Unseen Data):
[[7 3]
 [2 8]]
"""

"""
Gaussian NB
Best Parameters: {'var_smoothing': 1e-09}
Best Cross-Validation Score (Training Accuracy): 0.9166666666666667

Test Data Metrics
Test Accuracy: 70.00%
Test F1 Score: 70.00%
Test Recall: 70.00%
Test Precision: 70.00%
Test Specificity: 70.00%
Test Balanced Accuracy: 70.00%
Test MCC: 0.40

Confusion Matrix (Unseen Data):
[[7 3]
 [3 7]]
"""


"""
LDA
Best Parameters: {'shrinkage': 0.5, 'solver': 'lsqr'}
Best Cross-Validation Score (Training Accuracy): 0.9000000000000001

Test Data Metrics
Test Accuracy: 75.00%
Test F1 Score: 74.94%
Test Recall: 75.00%
Test Precision: 75.25%
Test Specificity: 80.00%
Test Balanced Accuracy: 75.00%
Test MCC: 0.50

Confusion Matrix (Unseen Data):
[[8 2]
 [3 7]]
"""

"""
LogR
Best Parameters: {'C': 0.001, 'max_iter': 200, 'penalty': 'l2', 'solver': 'lbfgs'}
Best Cross-Validation Score (Training Accuracy): 0.9000000000000001

Test Data Metrics
Test Accuracy: 70.00%
Test F1 Score: 70.00%
Test Recall: 70.00%
Test Precision: 70.00%
Test Specificity: 70.00%
Test Balanced Accuracy: 70.00%
Test MCC: 0.40

Confusion Matrix (Unseen Data):
[[7 3]
 [3 7]]
"""

"""
SVM 
Best Parameters: {'C': 0.2, 'gamma': 0.3, 'kernel': 'rbf'}
Best Cross-Validation Score (Training Accuracy): 0.9166666666666667

Test Data Metrics
Test Accuracy: 70.00%
Test F1 Score: 70.00%
Test Recall: 70.00%
Test Precision: 70.00%
Test Specificity: 70.00%
Test Balanced Accuracy: 70.00%
Test MCC: 0.40

Confusion Matrix (Unseen Data):
[[7 3]
 [3 7]]
"""

"""
KNN
Best Parameters: {'algorithm': 'auto', 'metric': 'euclidean', 'n_neighbors': 7, 'weights': 'uniform'}
Best Cross-Validation Score (Training Accuracy): 0.9166666666666667

Test Data Metrics
Test Accuracy: 75.00%
Test F1 Score: 74.94%
Test Recall: 75.00%
Test Precision: 75.25%
Test Specificity: 80.00%
Test Balanced Accuracy: 75.00%
Test MCC: 0.50

Confusion Matrix (Unseen Data):
[[8 2]
 [3 7]]
"""
