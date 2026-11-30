import numpy as np
# from Training_data import X_train
def Predict_Next(w,b,x_train):
    m=x_train.shape[0]
    f_wb=0

    for i in range(0,m):
        f_wb_i=x_train[i] * w[i]
        f_wb=f_wb+f_wb_i

    f_wb=f_wb+b

    return f_wb

def Predict_All(x, w, b):
    f_wb= np.dot(x, w) + b
    return f_wb

# w=np.array([1,2000,20000,100])
# b=2
# x_test = np.array([2000, 4, 3, -50])
#
# data=np.genfromtxt('../Data/2026--11--29-28.csv',delimiter=',',skip_header=1)
# X_train = data[:, :4]
# Y_train = data[:, 4]
# print(Predict_All(X_train,w, b))

