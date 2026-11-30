import numpy as np
from Model_Prediction import Predict_Next
def Gradient(w,b,X_train,Y_train):

    dj_dw=0
    dj_db=0
    m=X_train.shape[0]

    for i in range(m):
        f_wb = Predict_Next(X_train[i], Y_train[i], w, b)

        for j in range(m):
            dj_dw_i=(f_wb-Y_train[i])*X_train[j]
            dj_db_i=(f_wb-Y_train[j])

            dj_dw+=dj_dw_i
            dj_db+=dj_db_i

    dj_dw=dj_dw/m
    dj_db=dj_db/m

