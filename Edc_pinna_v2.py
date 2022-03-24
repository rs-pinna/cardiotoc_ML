#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Python 3.8

@author: roberto pinna

Ml analysis on cardiotocography dataset for NSP target
https://archive.ics.uci.edu/ml/datasets/Cardiotocography

"""

import numpy as np
import pandas as pd
import scipy as sp
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn import metrics
from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier


#### VARIABLES INIT

FILE='CTG.xls'
N=2126

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

# dati continui
contin = ['LB', 'AC.1', 'FM.1', 'UC.1', 'DL.1', 'DS.1', 'DP.1', 'ASTV', 'MSTV',
          'ALTV', 'MLTV', 'Width', 'Min', 'Max', 'Nmax', 'Nzeros', 'Mode', 'Mean',
          'Median', 'Variance']

# dati categorici
categ = ['Tendency', 'A', 'B', 'C', 'D', 'E',
         'AD', 'DE', 'LD', 'FS', 'SUSP', 'CLASS']

# feature per ML
features =['LB', 'AC.1', 'FM.1', 'UC.1', 'DL.1', 'DP.1', 'ASTV',
          'MSTV', 'ALTV', 'MLTV', 'Width', 'Min', 'Max', 'Nmax',
          'Nzeros', 'Mode', 'Mean', 'Median', 'Variance', 'Tendency']

#features_subset = ['LB', 'AC.1', 'UC.1', 'DP.1', 'ASTV', 'MSTV', 'ALTV', 'Max', 'Mean']

# target per ML
target = ['NSP']

plt.close('all')

#### FUNCTIONS

def evaluates(model_, tag_, x_train_, y_train_, x_test_, y_test_):
    """
    Funzione che valuta le performance del modello
    
    Parameters
    ----------
    model_ : Module
        ML module
    tag_ : String
        Description string
    x_train_ : x train array
    y_train_ : y train array
    x_test_ : x test array
    y_test_ : y test array
    Returns
    -------
    None.
    """
    fl1 = open("KPI_%s.txt" %tag_, "w")
    fl1.write("#\n#%s\n" %tag_)
    fl1 = open("KPI_%s.txt" %tag_, "a")
    y_pred_ = np.reshape( model_.predict(x_test), (-1,1) )
    print("\n\n%s\n" %tag_)
    print("Accuracy on train set: %.3f" %(model_.score(x_train_, y_train_)))
    print("Accuracy on test set: %.3f" %(model_.score(x_test_, y_test_)))
    fl1.write("Accuracy on train set: %.3f\n" %(model_.score(x_train_, y_train_)))
    fl1.write("Accuracy on test set: %.3f\n" %(model_.score(x_test_, y_test_)))
    fl1.write( metrics.classification_report(y_test_, y_pred_) )
    fl1.close()
    cm_ = metrics.confusion_matrix(y_test_, y_pred_, labels=model_.classes_, normalize='true')
    disp = metrics.ConfusionMatrixDisplay(confusion_matrix=cm_, display_labels=model_.classes_)
    disp.plot()
    plt.title(tag_)
    plt.savefig("PLT_confusion_matrix_%s.png"%tag_, dpi=300, facecolor='w', edgecolor='w',
                format='png', transparent=False, pad_inches=0.2)

def plot_feat_imp(model_, tag_, feat_names):
    """
    Plot del peso delle features
    
    Parameters
    ----------
    model_ : Module
        ML module
    tag_ : String
        Description string
    feat_names : list
        feature labels
    Returns
    -------
    None.
    """
    n_features = len(feat_names)
    plt.barh(range(n_features), model_.feature_importances_, align='center' )
    plt.yticks(np.arange(n_features),feat_names )
    plt.xlabel('Feature importance')
    plt.ylabel('Feature')
    plt.grid()
    plt.savefig("PLT_feat_imp_%s.png" %tag_, dpi=300, facecolor='w', edgecolor='w',
                format='png', transparent=False, pad_inches=0.2)
##

#### MAIN

### carico i dataframe
df_raw = pd.read_excel(FILE, sheet_name=2, header=0, nrows=N, skiprows=[1])
df_data = pd.read_excel(FILE, sheet_name=1, header=1, nrows=N)
###

#### Preprocessing

### rimuovo le colonne vuote
df_rawF = df_raw.dropna(axis=1) 
df_dataF = df_data.dropna(axis=1) 
###

stat_raw = df_rawF.describe()
stat_data = df_dataF.describe()
print('\n###### RAW ######')
print(stat_raw)
df_rawF.info()

print('\n###### DATASET ######')
print(stat_data)
df_dataF.info()

## tolgo le features non rilevanti o ridondanti
df_rawF = df_rawF.drop(columns=['FileName','Date','SegFile', 'LBE', 'DR'])
df_dataF = df_dataF.drop(columns=['b','e','AC','FM','UC','DL','DS','DP','DR'])
##
## scelgo df_dataF perche' ha i dati gia' normalizzati nel tempo


## scalo il target tra -1 e 1
df_dataF[target] = (df_dataF[target]-2)   # -1: normal; 0: suspect; 1: pathologic
stat_data = df_dataF.describe()
##

print(df_dataF.columns)
print(df_dataF.head())
print( stat_data )

## identifico e filtro i valori che sono oltre le 5 sigma per le variabili continue
zscore = np.abs( sp.stats.zscore( df_dataF ) )
mask = (zscore < 5)
mask.loc[:,categ+target] = True
df_data_cl = df_dataF[mask]

Noutl = N - mask.describe().iloc[3]
print("\n#### Number of outliers\n", Noutl)
##

## sostituisco gli outlier con la media sulla colonna
for j in contin:
    df_data_cl[j].fillna(value=df_data_cl[j].mean(), inplace=True)

stat_data_cl = df_data_cl.describe()
##

#### Data visualization
df_data_cl.hist(column=contin, bins=50)
df_data_cl.boxplot(column=contin)
df_data_cl.boxplot(column=contin, by='NSP')


#### Correlation
corrMatrix = df_data_cl[contin+target].corr(min_periods=1)
corrMatrix.plot.bar(y='NSP')
plt.grid()
plt.savefig("PLT_correlation_bar.png", dpi=300, facecolor='w', edgecolor='w',
            format='png', transparent=False, pad_inches=0.2)

# seleziono solo il triangolo inferiore della matrice di correlazione
corrMatrix = corrMatrix.where(np.tril(corrMatrix)!=0)
plt.figure(figsize=(10,5), tight_layout=True )
sns.heatmap(np.abs(corrMatrix), cmap='jet', cbar=False, annot=True)
plt.savefig("PLT_correlation_mtx.png", dpi=300, facecolor='w', edgecolor='w',
            format='png', transparent=False, pad_inches=0.2)

# tolgo la feature anomala
df_data_cl = df_data_cl.drop(columns=['DS.1'])

#### Dataset split
x =  df_data_cl[features]
y = df_data_cl[target]
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)


#### 1 ML LinearSVM
TAG="LIN SVM"
linsvm = make_pipeline(StandardScaler(),
                       svm.LinearSVC( C=10., dual=False, random_state=0))    # inizializzo il classificatore
linsvm.fit(x_train, y_train.values.ravel())     # addestro il modello
evaluates(linsvm, TAG, x_train, y_train, x_test, y_test)    # calcolo i KPI
##

#### 2 ML SVM rbf
TAG="RBF SVM"
rbfsvm = make_pipeline(StandardScaler(),
                       svm.SVC(kernel='rbf', C= 10. , gamma=0.1, random_state=0))    # inizializzo il classificatore
rbfsvm.fit(x_train, y_train.values.ravel())     # addestro il modello
evaluates(rbfsvm, TAG, x_train, y_train, x_test, y_test)    # calcolo i KPI
##

#### 3 ML decision tree
TAG="TREE"
tree = DecisionTreeClassifier(max_depth=8, random_state=0)    # inizializzo il classificatore
tree.fit(x_train, y_train.values.ravel())    # addestro il modello
evaluates(tree, TAG, x_train, y_train, x_test, y_test)    # calcolo i KPI

# Plot importanza delle features
plt.figure(figsize=(10,5), tight_layout=True )
plt.title(TAG)
plot_feat_imp(tree, TAG, features)
##

#### 4 ML ensemble gbrt
TAG="GBRT"
gbrt = GradientBoostingClassifier(max_depth=3, learning_rate=0.1, random_state=0)    # inizializzo il classificatore
gbrt.fit(x_train, y_train.values.ravel())    # addestro il modello
evaluates(gbrt, TAG, x_train, y_train, x_test, y_test)    # calcolo i KPI

# Plot importanza delle features
plt.figure(figsize=(10,5), tight_layout=True )
plt.title(TAG)
plot_feat_imp(gbrt, TAG, features)
##

#### 5 ML MLP
TAG="MLP"
mlp = make_pipeline(StandardScaler(),
                    MLPClassifier(alpha=1, max_iter=1000, hidden_layer_sizes=(20,20), solver='adam', random_state=0))    # inizializzo il classificatore
mlp.fit(x_train, y_train.values.ravel())    # addestro il modello
evaluates(mlp, TAG, x_train, y_train, x_test, y_test)    # calcolo i KPI
##

#### EOF
