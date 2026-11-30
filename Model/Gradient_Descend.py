import numpy as np
from Gradient import Gradient

def Gradient_Descend(w,b,
                     alpha,number_of_iterations):

    for i in range(0,number_of_iterations):
        dj_dw,dj_db=Gradient(w,b)
        w=w- alpha * dj_dw
        b=b- alpha * dj_db

    return w,b

w=0
b=0
alpha=0.01
number_of_iterations=300
print(Gradient_Descend(w,b,alpha,number_of_iterations))