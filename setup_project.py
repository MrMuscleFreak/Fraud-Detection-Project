import subprocess
import sys
import os

# Helper functions
def run_command(cmd_list):
    """Run a command in shell and exit if it fails"""
    try:
        subprocess.check_call(cmd_list)
    except subprocess.CalledProcessError as e:
        print(f"Command failed: {e}")
        sys.exit(1)

# Install dependencies
print("Installing dependencies from requirements.txt...")
run_command([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

# Register venv as Jupyter kernel
kernel_name = "fraud-detection-venv"
display_name = "Python (fraud-detection-venv)"
print(f"Registering Jupyter kernel: {display_name}")
run_command([sys.executable, "-m", "ipykernel", "install", "--user",
             "--name", kernel_name, "--display-name", display_name])


print("Donload dataset from the following link:")
print("https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
print("After downloading, place the file as 'data/creditcard.csv'.\n")

# Ensure the data folder exists
data_dir = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(data_dir, exist_ok=True)
