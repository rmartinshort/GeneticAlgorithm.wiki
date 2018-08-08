This genetic algorithm class is quite simple and should work with any supervised Sklearn object. 

The problem description is also quite general, and is as follows:  

We have a dataframe X and we want to use the columns (features) of X to predict some target variable Y, which can either
be a vector (typically) or a matrix. X and Y have the same number of rows. We already have a preferred algorithm for learning the relationship between X and R (a Random Forest Classifier, for instance), but we want to select the optimal permutation of X features to train on. This is of particular importance when a model trained on all the columns of X would tend to overfit, and thus we need to reduce the size of the feature space. The Genetic Algorithm will select an estimate of the 'best' columns to train on.   

Here is an example of the code in action  

`from sklearn.svm import SVC`