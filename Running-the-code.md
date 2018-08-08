## Instructions for use 

This genetic algorithm class is quite simple and should work with any supervised Sklearn object. 

The problem description is also quite general, and is as follows:  

We have a dataframe X and we want to use the columns (features) of X to predict some target variable Y, which can either
be a vector (typically) or a matrix. X and Y have the same number of rows. We already have a preferred algorithm for learning the relationship between X and R (a Random Forest Classifier, for instance), but we want to select the optimal permutation of X features to train on. This is of particular importance when a model trained on all the columns of X would tend to overfit, and thus we need to reduce the size of the feature space. The Genetic Algorithm will select an estimate of the 'best' columns to train on.   

Here is an example of the code in action (assumes all the Sklearn libraries have been properly imported) 


`from GeneticAlgorithm import GeneticAlgorithm`  

`Y = feature_df['activityID']`  
`X = feature_df.drop(['activityID','subjectID'],axis=1)`  

`sc = StandardScaler()`  
`X_scaled = pd.DataFrame(sc.fit_transform(X),columns=X.columns)`  
`le = LabelEncoder()`  
`labels = le.fit_transform(Y)`  

`model = SVC()`  

`parameters = {`  
    `'classify__C': (1,10,50,80,100,150),`  
    `'classify__degree': (1,3,4),`  
    `'classify__kernel':("poly","rbf","sigmoid"),`  
`}`    

Test all these parameters using a grid search, to give a 'best_classifier', which is just the SCV object with optimal
hyperparameters.  

`GA = GeneticAlgorithm(X_scaled,labels,best_classifier,Niter=100 ,njobs=4)`  
`GA.fit()`  

plot the results   

`fig = plt.figure(figsize=(8,6))`  
`ax = fig.add_subplot(111)`  
`ax.plot(GA.fitness_evolution)`  
`ax.set_xlabel('GA Iteration')`  
`ax.set_ylabel('Test score')`  
`plt.grid()`  



