import numpy as np
from Gradient import Gradient
from Model_Prediction import X_train

def Gradient_Descend(x_normalized,w,b,
                     alpha,number_of_iterations):

    for i in range(0,number_of_iterations):
        dj_dw,dj_db=Gradient(x_normalized,w,b)
        w=w- alpha * dj_dw
        b=b- alpha * dj_db

    return w,b

mean=np.mean(X_train)
std=np.std(X_train)
x_normalized=(X_train-mean)/std

w=np.zeros(X_train.shape[1])
b=0
alpha=0.01
number_of_iterations=300
print(Gradient_Descend(x_normalized,w,b,alpha,number_of_iterations))