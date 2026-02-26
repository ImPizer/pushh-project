from flask import Flask, render_template, request, url_for
import numpy as np
import pandas as pd
import pickle

app = Flask(__name__)

# Load the dataset
df = pd.read_csv('zoo.csv')

# Hàm tính khoảng cách Euclidean
def calculate_distance(row, new_animal):
    dist = np.sqrt(
        (row['hair'] - new_animal['hair'])**2 +
        (row['feathers'] - new_animal['feathers'])**2 +
        (row['eggs'] - new_animal['eggs'])**2 +
        (row['milk'] - new_animal['milk'])**2 +
        (row['airborne'] - new_animal['airborne'])**2 +
        (row['aquatic'] - new_animal['aquatic'])**2 +
        (row['predator'] - new_animal['predator'])**2 +
        (row['toothed'] - new_animal['toothed'])**2 +
        (row['backbone'] - new_animal['backbone'])**2 +
        (row['breathes'] - new_animal['breathes'])**2 +
        (row['venomous'] - new_animal['venomous'])**2 +
        (row['fins'] - new_animal['fins'])**2 +
        (row['legs'] - new_animal['legs'])**2 +
        (row['tail'] - new_animal['tail'])**2 +
        (row['domestic'] - new_animal['domestic'])**2 +
        (row['catsize'] - new_animal['catsize'])**2
    )
    return dist

# Hàm dự đoán KNN
def predict_knn(new_animal, df, K=3):
    df['distance'] = df.apply(calculate_distance, axis=1, new_animal=new_animal)
    df_sorted = df.sort_values(by='distance')
    nearest_neighbors = df_sorted.head(K)
    vote = nearest_neighbors['class'].mode()[0]
    return vote

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Lấy dữ liệu từ form
        hair = int(request.form['hair'])
        feathers = int(request.form['feathers'])
        eggs = int(request.form['eggs'])
        milk = int(request.form['milk'])
        airborne = int(request.form['airborne'])
        aquatic = int(request.form['aquatic'])
        predator = int(request.form['predator'])
        toothed = int(request.form['toothed'])
        backbone = int(request.form['backbone'])
        breathes = int(request.form['breathes'])
        venomous = int(request.form['venomous'])
        fins = int(request.form['fins'])
        legs = int(request.form['legs'])
        tail = int(request.form['tail'])
        domestic = int(request.form['domestic'])
        catsize = int(request.form['catsize'])

        # Animal mới
        new_animal = {
            'hair': hair,
            'feathers': feathers,
            'eggs': eggs,
            'milk': milk,
            'airborne': airborne,
            'aquatic': aquatic,
            'predator': predator,
            'toothed': toothed,
            'backbone': backbone,
            'breathes': breathes,
            'venomous': venomous,
            'fins': fins,
            'legs': legs,
            'tail': tail,
            'domestic': domestic,
            'catsize': catsize
        }

        # Dự đoán kết quả
        prediction = predict_knn(new_animal, df, K=3)
        result = f"The predicted class for the new animal is: {prediction}"

    except ValueError:
        result = "Please enter valid data!"

    return render_template('result.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)
