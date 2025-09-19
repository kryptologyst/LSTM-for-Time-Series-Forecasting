# LSTM for Time Series Forecasting

This project demonstrates how to use a Long Short-Term Memory (LSTM) network to forecast future values in a time series. LSTMs are particularly well-suited for this task due to their ability to learn long-term dependencies in sequential data.

## Project Overview

The script performs the following steps:

1.  **Generates Synthetic Data**: Creates a sinusoidal time series with added noise to simulate real-world data.
2.  **Preprocesses the Data**: Scales the data to a range between 0 and 1 to improve model performance.
3.  **Creates Sequences**: Transforms the time series into input sequences and corresponding target values.
4.  **Builds and Trains the LSTM Model**: Constructs a simple LSTM model using TensorFlow and trains it on the prepared data.
5.  **Makes Predictions**: Uses the trained model to forecast future values.
6.  **Visualizes the Results**: Plots the actual vs. predicted values to evaluate the model's performance.

## Getting Started

### Prerequisites

- Python 3.x
- Pip (Python package installer)

### Installation

1.  **Clone the repository**:

    ```bash
    git clone https://github.com/your-username/your-repository.git
    cd your-repository
    ```

2.  **Create a virtual environment**:

    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the dependencies**:

    ```bash
    pip install -r requirements.txt
    ```

### Usage

To run the script and see the forecasting results, execute the following command:

```bash
python main.py
```

This will train the LSTM model and display a plot comparing the actual and predicted values.

## Project Structure

-   `main.py`: The main script containing the code for data generation, model training, and visualization.
-   `requirements.txt`: A list of the Python packages required to run the project.
-   `.gitignore`: A file specifying which files and directories to ignore in version control.
-   `README.md`: This file, providing an overview of the project.
