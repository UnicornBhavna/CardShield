import pandas as pd
import seaborn as sns
import plotly.express as px
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
import sklearn.metrics as mt

# Initialize global variables
all_performances = pd.DataFrame(columns=["model_name", "precision", "recall", "f1_score", "AUC"])
list_clf_name = []
list_pred = []
list_model = []

def fit_model(model, X_train, y_train):
    """
    Fit the model to the training data.
    """
    X_model = model.fit(X_train, y_train)
    return X_model

def add_list(name, model, y_pred):
    """
    Append model details and predictions to global lists.
    """
    global list_clf_name, list_pred, list_model
    list_clf_name.append(name)
    list_model.append(model)
    list_pred.append(y_pred)

def add_all_performances(name, precision, recall, f1_score, AUC):
    """
    Append model performance metrics to the global DataFrame.
    """
    global all_performances
    models = pd.DataFrame([[name, precision, recall, f1_score, AUC]],
                          columns=["model_name", "precision", "recall", "f1_score", "AUC"])
    # Use pd.concat instead of append
    all_performances = pd.concat([all_performances, models], ignore_index=True)
    # Remove duplicates
    all_performances = all_performances.drop_duplicates()

def calculate_scores(X_train, X_test, y_train, y_test, y_pred, name, model):
    """
    Calculate and record evaluation metrics for a model.
    """
    accuracy = accuracy_score(y_test, y_pred)
    precision = mt.precision_score(y_test, y_pred)
    recall = mt.recall_score(y_test, y_pred)
    f1_score = mt.f1_score(y_test, y_pred)
    AUC = roc_auc_score(y_test, y_pred)
    
    # Record metrics and predictions
    add_list(name, model, y_pred)
    add_all_performances(name, precision, recall, f1_score, AUC)

def model_performance(model, X_train, X_test, y_train, y_test, technique_name):
    """
    Train the model, make predictions, and evaluate its performance.
    """
    name = model.__class__.__name__ + "_" + technique_name
    try:
        x_model = fit_model(model, X_train, y_train)
        y_pred = x_model.predict(X_test)
        print(f"***** {name} DONE *****")
        calculate_scores(X_train, X_test, y_train, y_test, y_pred, name, model)
    except Exception as e:
        print(f"Error with model {name}: {e}")

def display_all_confusion_matrices(y_test):
    """
    Display confusion matrices for all models in a grid format.
    """
    column = 4
    row = (len(list_clf_name) + column - 1) // column  # Calculate the number of rows needed
    f, ax = plt.subplots(row, column, figsize=(20, 10), sharey='row')
    ax = ax.flatten()

    for i in range(len(list_clf_name)):
        cf_matrix = confusion_matrix(y_test, list_pred[i])
        disp = ConfusionMatrixDisplay(cf_matrix)
        disp.plot(ax=ax[i], xticks_rotation=45)
        disp.ax_.set_title(f"{list_clf_name[i]}\nAccuracy: {accuracy_score(y_test, list_pred[i]):.4f}\nAUC: {roc_auc_score(y_test, list_pred[i]):.4f}",
                           fontsize=14)
        disp.im_.colorbar.remove()
        disp.ax_.set_xlabel('')
        if i != 0:
            disp.ax_.set_ylabel('')
    
    # Adjust layout and add colorbar
    plt.tight_layout()
    f.suptitle("Confusion Matrices for All Models", fontsize=16, y=1.02)
    f.colorbar(disp.im_)
    plt.show()
