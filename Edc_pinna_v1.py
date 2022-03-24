#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Oct 23 18:26:40 2021

@author: roberto pinna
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


##### FUNCTIONS






##### VARIABLE

file='CTG.xls'
N=2126

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

contin = ['LB', 'AC.1', 'FM.1', 'UC.1', 'DL.1', 'DS.1', 'DP.1', 'ASTV', 'MSTV', 'ALTV', 'MLTV', 'Width', 'Min', 'Max', 'Nmax', 'Nzeros', 'Mode', 'Mean', 'Median', 'Variance', 'CLASS']
categ = ['Tendency', 'A', 'B', 'C', 'D', 'E', 'AD', 'DE', 'LD', 'FS', 'SUSP']

features=['LB', 'AC.1', 'FM.1', 'UC.1', 'DL.1', 'DP.1', 'ASTV', 'MSTV', 'ALTV', 'MLTV', 'Width', 'Min', 'Max', 'Nmax', 'Nzeros', 'Mode', 'Mean', 'Median', 'Variance', 'Tendency'] #, 'CLASS']

target = ['NSP']

plt.close('all')

##### MAIN

### carico i dataframe
df_raw = pd.read_excel(file, sheet_name=2, header=0, nrows=N, skiprows=[1])
df_data = pd.read_excel(file, sheet_name=1, header=1, nrows=N)
###

### data cleaning
df_rawF = df_raw.dropna(axis=1) 
df_dataF = df_data.dropna(axis=1) 
###

"""
stat_raw = df_rawF.describe()
stat_data = df_dataF.describe()
print('\n###### RAW ######')
print(stat_raw)
df_rawF.info()

print('\n###### DATA ######')
print(stat_data)
df_dataF.info()


"""

df_rawF = df_rawF.drop(columns=['FileName','Date','SegFile', 'LBE', 'DR'])   # tolgo i valori non rilevanti

df_dataF = df_dataF.drop(columns=['b','e','AC','FM','UC','DL','DS','DP','DR'])   # tolgo i valori non rilevanti

print(df_dataF.columns)
print(df_dataF.head())

##

### porto avanti solo df_data perchè ha i dati già normalizzati nel tempo

### Normalizzazione dati
# normalizzo class tra 0 e 1
df_dataF['CLASS'] = (df_dataF['CLASS']-df_dataF['CLASS'].min()) / (df_dataF['CLASS'].max()-df_dataF['CLASS'].min())

# normalizzo il target tra -1 e 1
df_dataF[target] = (df_dataF[target]-2)   # -1: normal; 0: suspect; 1: pathologic
###

stat_data = df_dataF.describe()


print( stat_data )

### identifico e filtro i valori che sono oltre le 3 sigma per le variabili continue
zscore = np.abs( sp.stats.zscore( df_dataF ) )     
mask = (zscore < 5)
#mask = (zscore < 3).all(axis=1)
mask.loc[:,categ+target] = True
df_data_cl = df_dataF[mask]
###

Noutl = N - mask.describe().iloc[3]

### sostituisco i nan con la media sulle colonne
for j in contin:
    df_data_cl[j].fillna(value=df_data_cl[j].mean(), inplace=True)


stat_data_cl = df_data_cl.describe()
###



# Data visualization

#df_data_cl.boxplot(column=contin, by='NSP')
#df_data_cl.hist(column=contin, bins=50)

#### correlation
corrMatrix = df_data_cl.corr(min_periods=3)
df_data_cl = df_data_cl.drop(columns=['DS.1'])   # tolgo i valori non rilevanti.
corrMatrix = df_data_cl.corr(min_periods=3)
corrMatrix.plot.bar(y='NSP')

corrMatrix = corrMatrix.where(np.tril(corrMatrix)!=0)       # seleziono solo il triangolo inferiore della matrice di correlazione
plt.figure(figsize=(10,5), tight_layout=True )
sns.heatmap(corrMatrix, annot=True)

#### Preprocessing
x =  df_data_cl[features]
y = df_data_cl[target]
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)


#### ML regression
"""
poly = PolynomialFeatures(degree=1)
x_ = poly.fit_transform(x)
x_train, x_test, y_train, y_test = train_test_split(x_, y, test_size=0.5)
lm = LinearRegression()     # inizializzo la regressione
lm.fit(x_train, y_train)

print(lm.coef_)     # coefficenti di interpolazione
print(lm.intercept_)    # intercetta di interpolazione

predictions = lm.predict(x_test)//1
residuals = (predictions - y_test)

plt.figure(figsize=(10,5), tight_layout=True )
sns.histplot(residuals)
plt.xlabel('Error [%]')
plt.ylabel('Frequency [a.u.]')
"""

## ML LinearSVM
print("\n\nML LinearSVM")
clf = make_pipeline(StandardScaler(), svm.LinearSVC(dual=False))     # inizializzo il classificatore SVM con i dati standardizzati
clf.fit(x_train, y_train.values.ravel())
y_pred = np.reshape( clf.predict(x_test), (-1,1) )

"""
accu = metrics.accuracy_score(y_test, y_pred)
pre, rec, f1, supp = metrics.precision_recall_fscore_support(y_test, y_pred, labels=[-1,0,1])
print('\nLinearSVM score: %.3f %%' %(accu*100) )
"""

print( metrics.classification_report(y_test, y_pred) )

cm = metrics.confusion_matrix(y_test, y_pred, labels=clf.classes_, normalize='true')
disp = metrics.ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clf.classes_)
disp.plot()
plt.title('LinearSVM')


"""
plt.figure(figsize=(10,5), tight_layout=True )
sns.histplot(y_test.correct, discrete=True, stat='density')
plt.xlabel('Error')
plt.ylabel('Frequency [a.u.]')
plt.grid()
"""

## ML SVM rbf
print("\n\nML SVM rbf")
clf = make_pipeline(StandardScaler(), svm.SVC(kernel='rbf'))     # inizializzo il classificatore SVM con i dati standardizzati
clf.fit(x_train, y_train.values.ravel())
score = clf.score(x_test, y_test)
y_pred = np.reshape( clf.predict(x_test), (-1,1) )

"""
accu = metrics.accuracy_score(y_test, y_pred)
pre, rec, f1, supp = metrics.precision_recall_fscore_support(y_test, y_pred, labels=[-1,0,1])
print('\nrbf SVM score: %.3f %%' %(accu*100) )
"""

print( metrics.classification_report(y_test, y_pred) )

cm = metrics.confusion_matrix(y_test, y_pred, labels=clf.classes_, normalize='true')
disp = metrics.ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clf.classes_)
disp.plot()
plt.title('RBF SVM')



## ML decision tree
print("\n\nML decision tree")
clf = make_pipeline(StandardScaler(), DecisionTreeClassifier())     # inizializzo il classificatore SVM con i dati standardizzati
clf.fit(x_train, y_train.values.ravel())
score = clf.score(x_test, y_test)
y_pred = np.reshape( clf.predict(x_test), (-1,1) )


## da mettere in una funzione
"""
accu = metrics.accuracy_score(y_test, y_pred)
pre, rec, f1, supp = metrics.precision_recall_fscore_support(y_test, y_pred, labels=[-1,0,1])
print('\nDecision Tree: %.3f %%' %(accu*100) )
"""

print( metrics.classification_report(y_test, y_pred) )

cm = metrics.confusion_matrix(y_test, y_pred, labels=clf.classes_, normalize='true')
disp = metrics.ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clf.classes_)
disp.plot()
plt.title('Decision Tree')

## ML ensemble gbrt
print("\n\nML decision tree")
gbrt = make_pipeline(StandardScaler(), DecisionTreeClassifier())     # inizializzo il classificatore SVM con i dati standardizzati
clf.fit(x_train, y_train.values.ravel())
score = clf.score(x_test, y_test)
y_pred = np.reshape( clf.predict(x_test), (-1,1) )

###




