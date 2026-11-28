from Training_data import Train_Data

def Predict_Next(w,b,x_train,y_train):
    m=x_train.shape[0]
    f_wb=0

    for i in range(0,m):
        f_wb_i=x_train[i] * w[i]
        f_wb=f_wb+f_wb_i

    f_wb=f_wb+b

    return f_wb

"""
ALSO A WAY FOR PREDICTING FUNCTION
"""

# def predict(x, w, b):
#     """
#     single predict using linear regression
#     Args:
#       x (ndarray): Shape (n,) example with multiple features
#       w (ndarray): Shape (n,) model parameters
#       b (scalar):             model parameter
#
#     Returns:
#       p (scalar):  prediction
#     """
#     p = np.dot(x, w) + b
#     return p