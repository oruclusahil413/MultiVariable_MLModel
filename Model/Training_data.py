import os
import numpy as np
import random
from datetime import datetime

X_train = np.zeros((100, 4), dtype=int)
Y_train = np.zeros((100, 1), dtype=int)

for i in range(100):
    size = random.randint(300, 6000)
    number_of_bedrooms = random.randint(1, 10)
    number_of_floor = random.randint(1, 4)
    age_of_home = -random.randint(0, 100)

    cost_of_home = size + 2000 * number_of_bedrooms + 30000 * number_of_floor + 100 * age_of_home

    X_train[i] = [size, number_of_bedrooms, number_of_floor, age_of_home]
    Y_train[i] = cost_of_home

Train_Data = np.hstack([X_train, Y_train])

if __name__ == "__main__":
    save_data = input("CSV kimi yadda saxlamaq üçün 1 daxil edin: ")
    if save_data == "1":
        folder = os.path.join("..", "data")
        os.makedirs(folder, exist_ok=True)

        now = datetime.now().strftime("%Y--%m--%d-%S")
        file_path = os.path.join(folder, f"{now}.csv")

        np.savetxt(
            file_path,
            Train_Data,
            delimiter=",",
            fmt="%d",
            header="size,number_of_bedrooms,number_of_floor,age_of_home,cost_of_home",
            comments=""
        )
        print("Yadda saxlanıldı:", os.path.abspath(file_path))