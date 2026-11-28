import numpy as np
import math
import random

X_train=np.zeros((100,4),dtype=int)
Y_train=np.zeros((100,1),dtype=int)

for i in range(100):
    size=random.randint(300,6000)
    number_of_bedrooms=random.randint(1,10)
    number_of_floor=random.randint(1,4)
    age_of_home=random.randint(0,100)
    age_of_home=age_of_home * (-1)

    cost_of_home=size+2000*number_of_bedrooms+30000*number_of_floor+100*age_of_home

    X_train[i]=[size,number_of_bedrooms,number_of_floor,age_of_home]
    Y_train[i]=cost_of_home

Train_Data=np.hstack([X_train,Y_train])

print(Train_Data)