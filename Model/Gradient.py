import numpy as np
from Model_Prediction import Predict_Next,X_train,Y_train

def Gradient(w,b):

    dj_dw=np.zeros(w.shape[0])
    dj_db=0
    m=X_train.shape[0]
    n=X_train.shape[1]

    for i in range(m):
        f_wb = Predict_Next(w,b,X_train[i])

        for j in range(n):
            dj_dw_i=(f_wb-Y_train[i])*X_train[j]
            dj_db_i=(f_wb-Y_train[j])

            dj_dw+=dj_dw_i
            dj_db+=dj_db_i

    dj_dw=dj_dw/m
    dj_db=dj_db/m

    return dj_dw,dj_db
