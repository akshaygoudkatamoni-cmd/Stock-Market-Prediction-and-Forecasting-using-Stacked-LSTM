# Stock Market Prediction and Forecasting Using Stacked LSTM

Time-series stock closing price prediction and 30-day ahead forecasting for Apple Inc. (`AAPL`) using a 3-layer Stacked LSTM neural network built with TensorFlow/Keras in a Jupyter notebook.

> **Disclaimer:** This project is for educational and experimental purposes only and should not be used for real-world financial or investment decisions.

## Project Structure

```text
.
├── AAPL.csv      # Historical AAPL daily stock data (2015-05-27 to 2020-05-22)
├── main.ipynb    # Data exploration, preprocessing, LSTM training, evaluation, and forecasting
└── README.md
```

## Dataset

`AAPL.csv` contains **1,258 daily records** of Apple Inc. stock from **2015-05-27** to **2020-05-22**.

- **Columns:** `Unnamed: 0`, `symbol`, `date`, `close`, `high`, `low`, `open`, `volume`, `adjClose`, `adjHigh`, `adjLow`, `adjOpen`, `adjVolume`, `divCash`, `splitFactor`
- **Target Feature:** `close` (univariate closing price, ranging from **\$90.34** to **\$327.20**)

## Methodology

1. **Data Loading & Exploration** — Loads `AAPL.csv` with `pandas`, extracts the `close` price series, and visualizes the historical trend with `matplotlib`.
2. **Scaling** — Normalizes closing prices to `[0, 1]` using `MinMaxScaler(feature_range=(0, 1))`.
3. **Train / Test Split** — Performs a chronological 65% / 35% split:
   - Training set: **817** records
   - Test set: **441** records
4. **Sequence Generation** — Converts the series into supervised learning windows with `time_step = 100` (using the previous 100 trading days to predict the next day):
   - `X_train`: `(716, 100, 1)` | `y_train`: `(716,)`
   - `X_test`: `(340, 100, 1)` | `ytest`: `(340,)`
5. **Model Architecture** — 3-layer Stacked LSTM followed by a single `Dense` output layer:

   | Layer | Type | Output Shape | Parameters |
   | --- | --- | --- | ---: |
   | `lstm_3` | `LSTM(50, return_sequences=True)` | `(None, 100, 50)` | 10,400 |
   | `lstm_4` | `LSTM(50, return_sequences=True)` | `(None, 100, 50)` | 20,200 |
   | `lstm_5` | `LSTM(50)` | `(None, 50)` | 20,200 |
   | `dense_1` | `Dense(1)` | `(None, 1)` | 51 |
   | **Total** | | | **50,851** |

   - **Loss:** `mean_squared_error`
   - **Optimizer:** `adam`
   - **Training:** `epochs=100`, `batch_size=64`, `validation_data=(X_test, ytest)`

6. **Evaluation & Visualization** — Generates train and test predictions, inverse-transforms predictions back to USD scale, computes RMSE, and plots actual vs. predicted series.
7. **30-Day Future Forecasting** — Takes the last 100 scaled closing prices (`test_data[341:]`) and autoregressively predicts the next 30 steps, feeding each predicted value back into the input window. Plots the forecast alongside the preceding 100 days, the recent tail (`df3[1200:]`), and the full series.

## Results (Recorded in Notebook)

Training progressed over 100 epochs on the scaled `[0, 1]` target:

- **Epoch 1:** `loss = 0.0171` | `val_loss = 0.0514`
- **Epoch 100:** `loss = 1.2774e-04` | `val_loss = 7.6891e-04` (corresponding to scaled MSE losses; roughly `0.0113` train RMSE and `0.0277` validation RMSE on the `[0, 1]` scale)

## Requirements

- Python 3.x
- `pandas`
- `numpy`
- `matplotlib`
- `scikit-learn`
- `tensorflow` (with Keras)
- `jupyter` (or VS Code with the Jupyter extension)

Install dependencies with:

```bash
pip install pandas numpy matplotlib scikit-learn tensorflow jupyter
```

## Getting Started

1. Launch Jupyter Notebook from the project directory:

   ```bash
   jupyter notebook
   ```

2. Open [main.ipynb](main.ipynb).
3. Ensure `AAPL.csv` is in the same directory as `main.ipynb`.
4. Run all cells sequentially to train the model, inspect the plots, and generate the 30-day forecast.

## Known Caveats & Potential Improvements

- **RMSE Scale Mismatch:** In `main.ipynb`, `train_predict` and `test_predict` are inverse-transformed to USD before calling `mean_squared_error`, while `y_train` and `ytest` remain scaled in `[0, 1]`. As a result, the raw RMSE outputs printed in the notebook (`142.77` train / `238.31` test) are not on the same scale and should not be interpreted as USD error. Inverse-transform `y_train` and `ytest` before computing RMSE for accurate dollar-denominated metrics.
- **Data Leakage:** `MinMaxScaler` is fit on the full dataset before the train/test split; fitting the scaler only on the training split and transforming the test split would avoid leakage.
- **Validation Set:** The test set is passed directly as `validation_data` during training. Using a dedicated validation split or walk-forward validation provides a cleaner evaluation.
- **Keras API Warning:** Replacing `input_shape=(100, 1)` on the first `LSTM` layer with an explicit `Input(shape=(100, 1))` layer removes the Keras `Sequential` deprecation warning.
- **Multivariate Features:** Incorporating additional features such as `open`, `high`, `low`, `volume`, or technical indicators could provide richer context beyond closing prices alone.
