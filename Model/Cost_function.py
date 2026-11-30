import numpy as np
from Model_Prediction import (Predict_Next,X_train,Y_train)

def CostFunction(w,b,x_train,y_train):

    m=x_train.shape[0]
    j_wb=0

    for i in range(0,m):

        f_wb = Predict_Next(w, b, x_train[i])

        j_wb_i=np.square(f_wb-y_train[i])
        j_wb=j_wb+j_wb_i

    j_wb = j_wb / (2 * m)
    return j_wb

