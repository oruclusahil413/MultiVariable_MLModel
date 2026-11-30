import numpy as np
from Model_Prediction import Predict_Next,Y_train

def Gradient(X_train,w,b):

    dj_dw=np.zeros(w.shape[0])
    dj_db=0
    m=X_train.shape[0]
    n=X_train.shape[1]

    for i in range(m):
        f_wb = Predict_Next(w,b,X_train[i])

        error=f_wb-Y_train[i]
        for j in range(n):
            dj_dw_i=error * X_train[i,j]

            dj_dw[j]+=dj_dw_i

        dj_db+=error

    dj_dw=dj_dw/m
    dj_db=dj_db/m

    return dj_dw,dj_db
