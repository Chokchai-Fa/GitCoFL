from gitcofl.decen_fl import DecentralizedFL
from dotenv import load_dotenv
import os
import time
import threading
import subprocess
import psutil
import datetime
import signal

from model1 import CNN, load_data_set
import torch
import uuid

id = str(uuid.uuid4())[:3]

FL_INTERVAL = 5
REPO_PATH = "./fl_process-"+ id
load_dotenv()

torch.set_num_threads(1)

trainloader, testloader, valloader = load_data_set('./data')

# Initialize centralized federated learning with a Git repository and scheduling
fl = DecentralizedFL(
    repo_path=REPO_PATH, 
    git_repo_url=os.environ.get('GIT_FL_REPO'), 
    access_token=os.environ.get('GIT_ACCESS_TOKEN'),
    git_email=os.environ.get('GIT_EMAIL'),
    git_api_url=os.environ.get('GIT_API_URL', 'https://api.github.com'),
    model_library='pytorch', 
    model=CNN(),
    fl_algorithm='FedAvg',
    train_loader=trainloader,
    test_loader=testloader,
    val_loader=valloader,
    local_epochs=5,
    total_fl_rounds=5,
    sampling_no=int(os.environ.get('SAMPLE_NO')),
    interval=FL_INTERVAL)

try:
    fl.start()  # Starts the federated learning process with scheduled checks
except KeyboardInterrupt:
    print("Process interrupted by user")
except Exception as e:
    print(f"Error in FL process: {str(e)}")
finally:
    print("Stopping federated learning...")
    # Stop network monitoring