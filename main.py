# Import the warnings module to handle warning messages
import warnings
# Import argparse to handle command-line arguments
import argparse
# Import logging to record program events and messages
import logging
# Import pandas library for data manipulation and analysis
import pandas as pd
# Import numpy library for numerical operations
import numpy as np
# Import mean_squared_error, mean_absolute_error, and r2_score from sklearn for model evaluation
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
# Import train_test_split to split data into training and testing sets
from sklearn.model_selection import train_test_split
# Import ElasticNet model for regression
from sklearn.linear_model import ElasticNet

import mlflow
import mlflow.sklearn

# Configure logging to show only warning level messages and above
logging.basicConfig(level=logging.WARN)
# Create a logger object with the current module's name
logger = logging.getLogger(__name__)

# Create an argument parser object to handle command-line arguments
parser = argparse.ArgumentParser()
# Add an argument for alpha (regularization parameter) with default value 0.5
parser.add_argument("--alpha", type=float, required=False, default=0.5)
# Add an argument for l1_ratio (mixing parameter) with default value 0.5
parser.add_argument("--l1_ratio", type=float, required=False, default=0.5)
# Parse the command-line arguments and store them in args
args = parser.parse_args()

# Define a function to evaluate model performance metrics
def eval_metrics(actual, pred):
    # Calculate Root Mean Squared Error by taking square root of mean squared error
    rmse = np.sqrt(mean_squared_error(actual, pred))
    # Calculate Mean Absolute Error between actual and predicted values
    mae = mean_absolute_error(actual, pred)
    # Calculate R-squared score to measure how well the model fits the data
    r2 = r2_score(actual, pred)
    # Return all three metrics as a tuple
    return rmse, mae, r2


# Check if this script is being run directly (not imported as a module)
if __name__ == "__main__":
    # Ignore all warning messages during execution
    warnings.filterwarnings("ignore")
    # Set random seed to 40 for reproducible results
    np.random.seed(40)

    # Read the CSV file containing wine quality data into a pandas DataFrame
    data = pd.read_csv("data/red-wine-quality.csv")
    # Save the DataFrame back to CSV file without row index numbers
    data.to_csv("data/red-wine-quality.csv", index=False)

    # Split the dataset into training (75%) and testing (25%) sets randomly
    train, test = train_test_split(data)

    # Remove the "quality" column from training data to create feature matrix
    train_x = train.drop(["quality"], axis=1)
    # Remove the "quality" column from test data to create feature matrix
    test_x = test.drop(["quality"], axis=1)
    # Extract only the "quality" column from training data as target variable
    train_y = train[["quality"]]
    # Extract only the "quality" column from test data as target variable
    test_y = test[["quality"]]

    # Get the alpha value from command-line arguments
    alpha = args.alpha
    # Get the l1_ratio value from command-line arguments
    l1_ratio = args.l1_ratio

    # Create an ElasticNet regression model with specified alpha, l1_ratio, and random seed
    lr = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
    # Train the model using training features and training target values
    lr.fit(train_x, train_y)

    # Use the trained model to predict quality values for test features
    predicted_qualities = lr.predict(test_x)

    # Calculate evaluation metrics by calling the eval_metrics function with test targets and predictions
    (rmse, mae, r2) = eval_metrics(test_y, predicted_qualities)

    # Print a formatted message showing the model parameters used
    print("Elasticnet model (alpha={:f}, l1_ratio={:f}):".format(alpha, l1_ratio))
    # Print the Root Mean Squared Error value
    print("  RMSE: %s" % rmse)
    # Print the Mean Absolute Error value
    print("  MAE: %s" % mae)
    # Print the R-squared score value
    print("  R2: %s" % r2)
