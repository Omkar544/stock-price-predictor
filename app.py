# app.py

from flask import Flask, render_template, request
from model.predictor import fetch_stock_data, train_model, load_model

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    accuracy = None
    ticker = None

    if request.method == 'POST':
        ticker = request.form['ticker'].upper()

        try:
            # Fetch data and train model
            df = fetch_stock_data(ticker)
            prediction, accuracy = train_model(df)
            prediction = round(prediction, 2)
            accuracy = round(accuracy, 4)

        except Exception as e:
            print(f"[❌] Error: {e}")
            prediction = "Error fetching data or training model."
            accuracy = "N/A"

    return render_template('index.html', prediction=prediction, accuracy=accuracy, ticker=ticker)

if __name__ == '__main__':
    app.run(debug=True)
