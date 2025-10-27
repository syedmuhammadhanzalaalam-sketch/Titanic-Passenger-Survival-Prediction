# -*- coding: utf-8 -*-
# Auto-generated from Jupyter notebook: Titanic Passenger Survival Prediction System using Train-Test Split Approach.ipynb
# Converted to a single Python script so you can run/compile it at once.
# Notes:
# - Markdown cells have been converted to comments.
# - IPython magics (e.g., %matplotlib inline) and shell commands (starting with !) are commented out.
# - If the notebook installed packages with pip, make sure those packages are installed beforehand.


################################################################################
# Markdown cell 1
# <br><br><br>
# <center> <h3 style="color:blue">========================================================</h3> </center>
# <center> <h3 style="color:green">In the Name of Allah, the Most Beneficent, the Most Merciful</h3> </center>
# <center> <h3 style="color:blue">========================================================</h3> </center>
# <br><br><br>
################################################################################


################################################################################
# Markdown cell 2
#         *----------------------------- AUTHOR_DETAILS -------------------------------*
#         |                                                                            |
#         |        Project Title  = Titanic Passenger Survival Prediction System       |
#         |                                                                            |
#         |        Author         =  Dr. Muhammad Awais Qureshi                               
#         |                                                                            |
#         |        License        = Public Domain                                      |
#         |                                                                            |
#         |        Version        = 1.0                                                |
#         |                                                                            |
#         *----------------------------------------------------------------------------*
################################################################################


################################################################################
# Markdown cell 3
# <br><br><br>
# <center> <h2 style="color:green">-------------------- PROJECT PURPOSE --------------------</h2> </center>
# <br>
# <center><h3>
# The main purpose of this Project is to demonstrate how the Titanic Passenger Survival Problem can be treated as a Supervised Machine Learning Problem using Python and Scikit-learn Machine Learning Toolkit </h3>
# <br>
# <center><h3> For this Purpose, In Sha Allah, we will execute the Machine Learning Cycle </h3>
# <br>
# <center> <h2 style="color:green">-------------------------------------------------------------------------</h2> </center>
# <br><br><br>
################################################################################


################################################################################
# Markdown cell 4
# <h1 style="color:red">Titanic Passenger Survival Prediction System – Machine Learning Cycle</h1>
################################################################################


################################################################################
# Markdown cell 5
# # Machine Learning Cycle
# 
# ### Four phases of a Machine Learning Cycle are
# 
# ### Training Phase
# 
#     Build the Model using Training Data
# 
# ### Testing Phase
# 
#      Evaluate the performance of Model using Testing Data
# 
# ### Application Phase
# 
#      Deploy the Model in the Real-world, to predict Real-time unseen Data
# 
# ### Feedback Phase
# 
#     Take Feedback from the Users and Domain Experts to improve the Model
# 
################################################################################


################################################################################
# Markdown cell 6
# <h1 style="color:red">Executing Machine Learning Cycle Using a Single File</h1>
################################################################################


################################################################################
# Markdown cell 7
# ### In Sha Allah, we will follow the following steps to execute the Machine Learning Cycle Using a Single File
# 
# #### Step 1: Import Libraries
# 
# #### Step 2: Load Sample Data
# 
# #### Step 3: Understand and Pre-process Sample Data
#     
#     Step 3.1: Understand Sample Data
#     
#     Step 3.2: Pre-process Sample Data
# 
# #### Step 4: Feature Extraction 
# 
# #### Step 5: Label Encoding (Input and Output is converted in Numeric Representation)
# 
#     Step 5.1: Train the Label Encoder
# 
#     Step 5.2: Label Encode the Output
# 
#     Step 5.3: Label Encode the Input 
# 
# #### Step 6: Execute the Training Phase
# 
#     Step 6.1: Splitting Sample Data into Training Data and Testing Data 
# 
#     Step 6.2: Splitting Input Vectors and Outputs / Labels of Training Data
# 
#     Step 6.3: Train the Support Vector Classifier
# 
#     Step 6.4: Save the Trained Model
# 
# #### Step 7: Execute the Testing Phase 
# 
#     Step 7.1: Splitting Input Vectors and Outputs/Labels of Testing Data
#     
#     Step 7.2: Load the Saved Model
#     
#     Step 7.3: Evaluate the Performance of Trained Model
# 
#         Step 7.3.1: Make Predictions with the Trained Model on Testing Data
# 
#     Step 7.4: Calculate the Accuracy Score
# 
# #### Step 8: Execute the Application Phase 
# 
#     Step 8.1: Take Input from User 
# 
#     Step 8.2: Convert User Input into Feature Vector (Exactly Same as Feature Vectors of Sample Data)
# 
#     Step 8.3: Label Encoding of Feature Vector (Exactly Same as Label Encoded Feature Vectors of Sample Data)
# 
#     Step 8.4: Load the Saved Model
# 
#     Step 8.5: Model Prediction
# 
#          Step 8.5.1: Apply Model on the Label Encoded Feature Vector of unseen instance and return Prediction to the User
# 
# #### Step 9: Execute the Feedback Phase 
# 
# #### Step 10: Improve the Model based on Feedback
################################################################################


################################################################################
# Markdown cell 8
# # Step 1: Import Libraries
################################################################################


################################################################################
# Code cell 9
# !pip install numpy   # (converted from shell escape)
# !pip install pandas   # (converted from shell escape)
# !pip install scikit-learn   # (converted from shell escape)
# !pip install prettytable   # (converted from shell escape)
# !pip install astropy   # (converted from shell escape)
################################################################################


################################################################################
# Code cell 10
# Import Libraries

import numpy as np
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn import svm
from sklearn.metrics import accuracy_score

from prettytable import PrettyTable   
from astropy.table import Table, Column
################################################################################


################################################################################
# Markdown cell 11
# # Step 2: Load Sample Data
################################################################################


################################################################################
# Code cell 12
# Load Sample Data

''' 
*---------------------- LOAD_SAMPLE_DATA ------------------------*
|     Function: read_csv()                                       |
|             Purpose: Read a dataset in CSV file format         |
|     Arguments:                                                 |
|             path: Path to dataset file                         |
|             dataset: Dataset file name                        |
|     Return:                                                    |
|             dataset: Dataset in DataFrame format               |
*----------------------------------------------------------------*
'''
 
sample_data = pd.read_csv("sample-data.csv")

print("\n\nSample Data:")
print("============\n")
pd.set_option("display.max_rows", None, "display.max_columns", None)
print(sample_data)
################################################################################


################################################################################
# Markdown cell 13
# # Step 3: Understand and Pre-process Sample Data
################################################################################


################################################################################
# Markdown cell 14
# ## Step 3.1: Understand Sample Data
################################################################################


################################################################################
# Code cell 15
# Understand Sample Data

print("\n\nAttributes in Sample Data:")
print("==========================\n")

print(sample_data.columns)

print("\n\nNumber of Instances in Sample Data:",sample_data["PClass"].count())
print("========================================\n")  
################################################################################


################################################################################
# Markdown cell 16
# ## Step 3.2: Pre-process Sample Data
#     o	Sample Data is already Preprocessed
#     o	No Preprocessing needs to be Performed 
################################################################################


################################################################################
# Markdown cell 17
# # Step 4: Feature Extraction
#     o	Features are already Extracted
#     o	No Feature Extraction needs to be Performed
################################################################################


################################################################################
# Markdown cell 18
# # Step 5: Label Encoding the Sample Data (Input and Output is converted in Numeric Representation)
################################################################################


################################################################################
# Markdown cell 19
# ## Step 5.1: Train the Label Encoder
################################################################################


################################################################################
# Code cell 20
# Train the Label Encoder

''' 
*------------------ TRAIN_LABEL_ENCODER --------------------*
|        Function: Fit()                                    |
|              Purpose: Fit or Train the Label Encoder      |
|        Arguments:                                         |
|               Labels: Target Values                       |
|        Return:                                            |
|               Instance: Returns an instance of self       |
*-----------------------------------------------------------*
''' 

# Labels

pclass = pd.DataFrame({"Pclass":["First","Second","Third"]})
gender = pd.DataFrame({"Gender":["Male","Female"]})
sibling = pd.DataFrame({"Sibling":["Zero","One","Two","Three"]})
embarked = pd.DataFrame({"Embarked":["Southampton","Cherbourg","Queenstown"]})
survived = pd.DataFrame({"Survived":["Yes","No"]})

# Initialize the Label Encoders 

pclass_label_encoder = LabelEncoder()
gender_label_encoder = LabelEncoder()
sibling_label_encoder = LabelEncoder()
embarked_label_encoder = LabelEncoder()
survived_label_encoder = LabelEncoder()

# Train the Label Encoders

pclass_label_encoder.fit(np.ravel(pclass))
gender_label_encoder.fit(np.ravel(gender))
sibling_label_encoder.fit(np.ravel(sibling))
embarked_label_encoder.fit(np.ravel(embarked))
survived_label_encoder.fit(np.ravel(survived))
################################################################################


################################################################################
# Markdown cell 21
# ## Step 5.2: Label Encode the Output
################################################################################


################################################################################
# Code cell 22
# Label Encoding of the Output

''' 
*------------------ LABEL_ENCODE_OUTPUT --------------------*
|        Function: Transform()                              |
|              Purpose: Transform Input (Categorical)       |
|                       into Numerical Representation       |
|        Arguments:                                         |
|              Attribute: Target values                     |
|        Return:                                            |
|              Attribute: Numerical Representation          |
*-----------------------------------------------------------*
'''

sample_data_encoded_output = sample_data.copy()
original_sample_data = sample_data.copy()

# Transform Output of into Numerical Representation

print("\n\nSurvived Attribute After Label Encoding:")
print("========================================\n")
sample_data["encoded_survived"] = survived_label_encoder.transform(sample_data['Survived'])
print(sample_data[["Survived", "encoded_survived"]])

# Print Original and Encoded Ouput Sample Data

sample_data_encoded_output[['PClass', 'Gender', 'Sibling', 'Embarked', 'Survived']] = sample_data[['PClass', 'Gender', 'Sibling', 'Embarked', 'encoded_survived']]
pd.set_option("display.max_rows", None, "display.max_columns", None)
print("\n\nOriginal Sample Data:")
print("=====================\n")
pd.set_option("display.max_rows", None, "display.max_columns", None)
print(original_sample_data)
print("\n\nSample Data after Label Encoding of Output:")
print("===========================================\n")
pd.set_option("display.max_rows", None, "display.max_columns", None)
print(sample_data_encoded_output)

# Save the Transformed Features into CSV File 

sample_data_encoded_output.to_csv(r'sample-data-encoded-output.csv', index = False, header = True)
################################################################################


################################################################################
# Markdown cell 23
# ## Step 5.3: Label Encode the Input
################################################################################


################################################################################
# Code cell 24
# Label Encoding of the Input

''' 
*------------------- LABEL_ENCODE_INPUT --------------------*
|        Function: Transform()                              |
|              Purpose: Transform Input (Categorical)       |
|                          into Numerical Representation    |
|        Arguments:                                         |
|              Attribute: Target values                     |
|        Return:                                            |
|              Attribute: Numerical Representation          |
*-----------------------------------------------------------*
'''

sample_data_encoded = sample_data_encoded_output.copy()
sample_data_encoded_output_orignal = sample_data_encoded_output.copy()

# Transform Input Attributes into Numerical Representation

print("\n\nPClass Attribute After Label Encoding:")
print("======================================\n")
sample_data_encoded_output["encoded_pclass"] = pclass_label_encoder.transform(sample_data_encoded_output['PClass'])
pd.set_option("display.max_rows", None, "display.max_columns", None)
print(sample_data_encoded_output[["PClass", "encoded_pclass"]])

print("\n\nGender Attribute After Label Encoding:")
print("======================================\n")
sample_data_encoded_output["encoded_gender"] = gender_label_encoder.transform(sample_data_encoded_output['Gender'])
pd.set_option("display.max_rows", None, "display.max_columns", None)
print(sample_data_encoded_output[["Gender", "encoded_gender"]])

print("\n\nSibling Attribute After Label Encoding:")
print("=======================================\n")
sample_data_encoded_output["encoded_sibling"] = sibling_label_encoder.transform(sample_data_encoded_output['Sibling'])
pd.set_option("display.max_rows", None, "display.max_columns", None)
print(sample_data_encoded_output[["Sibling", "encoded_sibling"]])

print("\n\nEmbarked Attribute After Label Encoding:")
print("========================================\n")
sample_data_encoded_output["encoded_embarked"] = embarked_label_encoder.transform(sample_data_encoded_output['Embarked'])
pd.set_option("display.max_rows", None, "display.max_columns", None)
print(sample_data_encoded_output[["Embarked", "encoded_embarked"]])

# Print Original and Encoded Sample Data

sample_data_encoded[['PClass', 'Gender', 'Sibling', 'Embarked', 'Survived']] = sample_data_encoded_output[['encoded_pclass', 'encoded_gender', 'encoded_sibling', 'encoded_embarked', 'Survived']]
print("\n\nOriginal Sample Data:")
print("=====================\n")
pd.set_option("display.max_rows", None, "display.max_columns", None)
print(original_sample_data)
print("\n\nSample Data after Label Encoding:")
print("=================================\n")
pd.set_option("display.max_rows", None, "display.max_columns", None)
print(sample_data_encoded)

# Save the Transformed Features into CSV File 

sample_data_encoded.to_csv(r'sample-data-encoded.csv', index = False, header = True)
################################################################################


################################################################################
# Markdown cell 25
# # Step 6: Execute the Training Phase 
################################################################################


################################################################################
# Markdown cell 26
# ## Step 6.1: Splitting Sample Data into Training Data and Testing Data
################################################################################


################################################################################
# Code cell 27
# Splitting Sample Data into Training Data and Testing Data

''' 
*------------------- SPLIT_SAMPLE_DATA ---------------------*
|        Function: train_test_split()                       |
|              Purpose: Split arrays or matrices into       |
|                       random train and test subsets       |
|        Arguments:                                         |
|              arrays: sequence of indexables               |
|              test_size: float or int                      |
|        Return:                                            |
|              splitting: list                              |
*-----------------------------------------------------------*
'''

training_data_encoded, testing_data_encoded = train_test_split( sample_data_encoded , test_size=0.2 , random_state=0 , shuffle = False)

# Save the Training and Testing Data into CSV File 

training_data_encoded.to_csv(r'training-data-encoded.csv', index = False, header = True)
testing_data_encoded.to_csv(r'testing-data-encoded.csv', index = False, header = True)

# print Training and Testing Data

print("\n\nTraining Data:")
print("==============\n")
pd.set_option("display.max_rows", None, "display.max_columns", None)
print(training_data_encoded)
print("\n\nTesting Data:")
print("==============\n")
pd.set_option("display.max_rows", None, "display.max_columns", None)
print(testing_data_encoded)
################################################################################


################################################################################
# Markdown cell 28
# ## Step 6.2: Splitting Input Vectors and Outputs / Labels of Training Data
################################################################################


################################################################################
# Code cell 29
# Splitting Input Vectors and Outputs / Labels of Training Data

'''
*---------------- SPLIT_INPUT_VECTORS_AND_LABELS --------------*
|        Function: iloc()                                      |
|            Purpose: Splitting Input Vector and Labels        |
|        Arguments:                                            |
|            Attribute: Name or Location Attribute to Split    |
|        Return:                                               |
|            Attribute: Split Attributes                       |
*--------------------------------------------------------------*
'''

print("\n\nInputs Vectors (Feature Vectors) of Training Data:")
print("==================================================\n")
input_vector_train = training_data_encoded.iloc[: , :-1]
print(input_vector_train)

print("\n\nOutputs/Labels of Training Data:")
print("================================\n")
print("  Survived")
output_label_train = training_data_encoded.iloc[: ,-1]
print(output_label_train)
################################################################################


################################################################################
# Markdown cell 30
# ## 6.3: Train the Support Vector Classifier
################################################################################


################################################################################
# Code cell 31
# Train the Support Vector Classifier

''' 
*--------------- TRAIN_SUPPORT_VECTOR_CLASSIFIER ------------------*
|       Function: svm.SVC()                                        |
|           Purpose: Train the Algorithm on Training Data          |
|       Arguments:                                                 |
|           Training Data: Provide Training Data to the Model      |
|       Return:                                                    |
|           Parameter: Model return the Training Parameters        |
*------------------------------------------------------------------*
'''

print("\n\nTraining the Support Vector Classifier on Training Data")
print("========================================================\n")
print("\nParameters and their values:")
print("============================\n")
svc_model = svm.SVC(gamma='auto',random_state=0)
svc_model.fit(input_vector_train,np.ravel(output_label_train))
print(svc_model)
################################################################################


################################################################################
# Markdown cell 32
# ## Step 6.4: Save the Trained Model
################################################################################


################################################################################
# Code cell 33
# Save the Trained Model

''' 
*--------------------- SAVE_THE_TRAINED_MODEL ---------------------*
|        Function: dump()                                          |
|             Purpose: Save the Trained Model on your Hard Disk    |
|        Arguments:                                                |
|             Model: Model Objects                                 |
|        Return:                                                   |
|             File: Trained Model will be Saved on Hard Disk       |
*------------------------------------------------------------------* 
'''

# Save the Model in a Pkl File

pickle.dump(svc_model, open('svc_trained_model.pkl', 'wb'))
################################################################################


################################################################################
# Markdown cell 34
# # Step 7: Execute the Testing Phase 
################################################################################


################################################################################
# Markdown cell 35
# ## Step 7.1: Splitting Input Vectors and Outputs/Labels of Testing Data
################################################################################


################################################################################
# Code cell 36
# Splitting Input Vectors and Outputs/Labels of Testing Data

'''
*---------------- SPLIT_INPUT_VECTORS_AND_LABELS --------------*
|        Function: iloc()                                      |
|            Purpose: Splitting Input Vector and Labels        |
|        Arguments:                                            |
|            Attribute: Name or Location Attribute to Split    |
|        Return:                                               |
|            Attribute: Split Attributes                       |
*--------------------------------------------------------------*
'''

print("\n\nInputs Vectors (Feature Vectors) of Testing Data:")
print("=================================================\n")
input_vector_test = testing_data_encoded.iloc[: , :-1]
print(input_vector_test)

print("\n\nOutputs/Labels of Testing Data:")
print("==============================\n")
print("  Survived")
output_label_test = testing_data_encoded.iloc[: ,-1]
print(output_label_test)
################################################################################


################################################################################
# Markdown cell 37
# ## Step 7.2: Load the Saved Model
################################################################################


################################################################################
# Code cell 38
# Load the Saved Model

''' 
*------------------- LOAD_SAVED_MODEL --------------------------*
|         Function: load()                                      |
|               Purpose: Method to Load Previously Saved Model  |
|         Arguments:                                            |
|               Model: Trained Model                            |
|         Return:                                               |
|               File: Saved Model will be Loaded in Memory      |
*---------------------------------------------------------------*
'''

# Load the Saved Model

model = pickle.load(open('svc_trained_model.pkl', 'rb'))
################################################################################


################################################################################
# Markdown cell 39
# ## Step 7.3: Evaluate the Machine Learning Model
# ### Step 7.3.1: Make Predictions with the Trained Models on Testing Data
################################################################################


################################################################################
# Code cell 40
# Evaluate the Machine Learning Model

''' 
*--------------------- EVALUATE_MACHINE_LEARNING_MODEL ----------------------*
|       Function: Predict()                                                  |
|             Purpose: Make a Prediction using Algorithm on Test Data        |
|       Arguments:                                                           |
|            Testing Data: Provide Test data to the Trained Model            |
|       Return:                                                              |
|            Predictions: Model return Predictions                           |
*----------------------------------------------------------------------------* 
'''

# Provide Test data to the Trained Model

model_predictions = model.predict(input_vector_test)
testing_data_encoded.copy(deep=True)
pd.options.mode.chained_assignment = None
testing_data_encoded["Predictions"] = model_predictions

# Save the Predictions into CSV File

testing_data_encoded.to_csv(r'model-predictions.csv', index = False, header = True)

model_predictions = testing_data_encoded 
print("\n\nPredictions Returned by svc_trained_model:")
print("==========================================\n")
print(model_predictions)
################################################################################


################################################################################
# Markdown cell 41
# ## Step 7.4: Calculate the Accuracy Score
################################################################################


################################################################################
# Code cell 42
# Calculate the Accuracy Score

''' 
/*------------------------ CALCULATE_ACCURACY_SCORE -------------------*
|          Function: accuracy_score()                                  |
|                Purpose: Evaluate the algorithm on Testing data       |
|          Arguments:                                                  |
|                Prediction: Predicted values                          |
|                Label: Actual values                                  |
|          Return:                                                     |
|                Accuracy: Accuracy Score                              |
*----------------------------------------------------------------------*
'''

# Calculate the Accuracy

model_accuracy_score = accuracy_score(model_predictions["Survived"],model_predictions["Predictions"])

print("\n\nAccuracy Score:")
print("===============\n")
print(round(model_accuracy_score,2))
################################################################################


################################################################################
# Markdown cell 43
# # Step 8: Execute the Application Phase
################################################################################


################################################################################
# Markdown cell 44
# ## Step 8.1: Take Input from User
################################################################################


################################################################################
# Code cell 45
# Take Input from User

''' 
*---------------- TAKE_USER_INPUT ----------------*
'''

pclass_input = input("\nPlease enter PClass here (First,Second,Third) : ").strip()
gender_input = input("\nPlease enter your Gender here (Male, Female) : ").strip()
sibling_input = input("\nPlease enter your Sibling here (Zero,One,Two,Three) : ").strip()
embarked_input = input("\nPlease enter Embarked here (Cherbourg,Southampton,Queenstown) : ").strip()
################################################################################


################################################################################
# Markdown cell 46
# ## Step 8.2: Convert User Input into Feature Vector (Exactly Same as Feature Vectors of Sample Data)
################################################################################


################################################################################
# Code cell 47
# Convert User Input into Feature Vector

user_input = pd.DataFrame({ 'PClass': [pclass_input],'Gender': [gender_input],'Sibling': [sibling_input],'Embarked': [embarked_input]})

print("\n\nUser Input Feature Vector:")
print("==========================\n")
print(user_input)
################################################################################


################################################################################
# Markdown cell 48
# ## Step 8.3: Label Encoding of Feature Vector (Exactly Same as Label Encoded Feature Vectors of Sample Data)
################################################################################


################################################################################
# Code cell 49
# Label Encoding

''' 
*----------------- TRANSFORM_UNSEEN_INTPUT_FEATURES ---------------*
|           Function: Transform()                                  |
|                 Purpose: Transform Input (Categorical) into      |
|                          Numerical Representation                |
|           Arguments:                                             |
|                 Attribute: Target values                         |
|           Return:                                                |
|                 Attribute: Numerical Representation              |
*------------------------------------------------------------------*   
'''

# Transform Input (Categorical) Attributes of Unseen Data into Numerical Representation

unseen_data_features = user_input.copy()
unseen_data_features["PClass"] = pclass_label_encoder.transform(user_input['PClass'])
unseen_data_features["Gender"] = gender_label_encoder.transform(user_input['Gender'])
unseen_data_features["Sibling"] = sibling_label_encoder.transform(user_input['Sibling'])
unseen_data_features["Embarked"] = embarked_label_encoder.transform(user_input['Embarked'])

print("\n\nUser Input Feature Vector:")
print("==========================\n")
print(user_input)

print("\n\nUser Input Encoded Feature Vector:")
print("==================================\n")
print(unseen_data_features)
################################################################################


################################################################################
# Markdown cell 50
# ## Step 8.4: Load the Saved Model
################################################################################


################################################################################
# Code cell 51
# Load the Saved Model

''' 
*----------------------- LOAD_SAVED_MODEL --------------------------*
|         Function: load()                                          |
|             Purpose: Method to Load Previously Saved Model        |
|         Arguments:                                                |
|               Model: Trained Model                                |
|         Return:                                                   |
|               File: Saved Model will be Loaded in Memory          |
*-------------------------------------------------------------------*
'''

# Load the Saved Model

model = pickle.load(open('svc_trained_model.pkl', 'rb'))
################################################################################


################################################################################
# Markdown cell 52
# ## Step 8.5: Model Prediction
# ### Step 8.5.1: Apply Model on the Label Encoded Feature Vector of unseen instance and return Prediction to the User
################################################################################


################################################################################
# Code cell 53
# Prediction of Unseen Instance

''' 
*----------------------------  MODEL_PREDICTION --------------------------*
|           Function: predict()                                           |
|                 Purpose: Use Trained Model to Predict the Output        |
|                          of Unseen Instances                            |
|           Arguments:                                                    |
|                 User Data: Label Encoded Feature Vector of              |
|                            Unseen Instances                             |
|           Return:                                                       |
|                 Survival: Survived or Not Survived                      |
*-------------------------------------------------------------------------*
'''

# Make a Prediction on Unseen Data

predicted_survival = model.predict(unseen_data_features)

if(predicted_survival == 1): 
    prediction = "SURVIVED"
if(predicted_survival == 0):
    prediction = "NOT SURVIVED"

# Add the Prediction in a Pretty Table

pretty_table = PrettyTable()
pretty_table.add_column("       ** Prediction **       ",[prediction])
print(pretty_table)
################################################################################


################################################################################
# Markdown cell 54
# # Step 9: Execute the Feedback Phase
# ## A Two-Step Process
# ### Step 01: After some time, take Feedback from
#     o	Domain Experts and Users on deployed Titanic Passenger Survival Prediction System
# ### Step 02: Make a List of Possible Improvements based on Feedback received
################################################################################


################################################################################
# Markdown cell 55
# # Step 10: Improve Model based on Feedback
# ### There is Always Room for Improvement
# ### Based on Feedback from Domain Experts and Users
#     o	Improve your Model
################################################################################


################################################################################
# Markdown cell 56
# <br><br><br>
# <center> <h3 style="color:blue">==========================================================</h3> </center>
# <center> <h3 style="color:green">JAZAK ALLAH KHAIR</h3> 
# <center> <h3 style="color:blue">==========================================================</h3> </center>
# <br><br><br>
################################################################################
