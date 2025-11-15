import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchinfo import summary as summary_info
from tqdm import tqdm
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score
from datetime import datetime
import os
import glob
import json
import copy
import matplotlib.pyplot as plt
import seaborn as sns

## constants
global_model_pattern = '*-global_weight.pth'
decen_model_pattern = '*-decen_merged_weight.pth'

def save_training_metrics(history_train, history_val, client_id, round_num, save_dir="./metrics"):
    """
    Save training metrics (F1 score, accuracy, loss) to text files and generate plots
    """
    os.makedirs(save_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    
    # Save metrics to text file
    metrics_file = os.path.join(save_dir, f"metrics_client_{client_id}_round_{round_num}_{timestamp}.txt")
    with open(metrics_file, 'w') as f:
        f.write(f"Training Metrics for Client {client_id} - Round {round_num}\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write("="*50 + "\n\n")
        
        f.write("TRAINING METRICS:\n")
        f.write("-"*20 + "\n")
        for epoch in range(len(history_train['loss'])):
            f.write(f"Epoch {epoch+1}:\n")
            f.write(f"  Loss: {history_train['loss'][epoch]:.4f}\n")
            f.write(f"  Accuracy: {history_train['acc'][epoch]*100:.2f}%\n")
            f.write(f"  F1-Score: {history_train['f1-score'][epoch]*100:.2f}%\n\n")
        
        f.write("VALIDATION METRICS:\n")
        f.write("-"*20 + "\n")
        for epoch in range(len(history_val['loss'])):
            f.write(f"Epoch {epoch+1}:\n")
            f.write(f"  Loss: {history_val['loss'][epoch]:.4f}\n")
            f.write(f"  Accuracy: {history_val['acc'][epoch]*100:.2f}%\n")
            f.write(f"  F1-Score: {history_val['f1-score'][epoch]*100:.2f}%\n\n")
        
        # Summary statistics
        f.write("SUMMARY:\n")
        f.write("-"*20 + "\n")
        f.write(f"Best Training Accuracy: {np.max(history_train['acc'])*100:.2f}% (Epoch {np.argmax(history_train['acc'])+1})\n")
        f.write(f"Best Training F1-Score: {np.max(history_train['f1-score'])*100:.2f}% (Epoch {np.argmax(history_train['f1-score'])+1})\n")
        f.write(f"Best Validation Accuracy: {np.max(history_val['acc'])*100:.2f}% (Epoch {np.argmax(history_val['acc'])+1})\n")
        f.write(f"Best Validation F1-Score: {np.max(history_val['f1-score'])*100:.2f}% (Epoch {np.argmax(history_val['f1-score'])+1})\n")
    
    print(f"Metrics saved to: {metrics_file}")
    
    # Generate and save plots
    create_training_plots(history_train, history_val, client_id, round_num, timestamp, save_dir)

def create_training_plots(history_train, history_val, client_id, round_num, timestamp, save_dir):
    """
    Create and save training plots for loss, accuracy, and F1-score
    """
    epochs = range(1, len(history_train['loss']) + 1)
    
    # Set style
    plt.style.use('seaborn-v0_8')
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Training Metrics - Client {client_id} Round {round_num}', fontsize=16, fontweight='bold')
    
    # Plot 1: Loss
    axes[0, 0].plot(epochs, history_train['loss'], 'b-', label='Training Loss', linewidth=2)
    axes[0, 0].plot(epochs, history_val['loss'], 'r-', label='Validation Loss', linewidth=2)
    axes[0, 0].set_title('Model Loss', fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Accuracy
    axes[0, 1].plot(epochs, np.array(history_train['acc'])*100, 'b-', label='Training Accuracy', linewidth=2)
    axes[0, 1].plot(epochs, np.array(history_val['acc'])*100, 'r-', label='Validation Accuracy', linewidth=2)
    axes[0, 1].set_title('Model Accuracy', fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: F1-Score
    axes[1, 0].plot(epochs, np.array(history_train['f1-score'])*100, 'b-', label='Training F1-Score', linewidth=2)
    axes[1, 0].plot(epochs, np.array(history_val['f1-score'])*100, 'r-', label='Validation F1-Score', linewidth=2)
    axes[1, 0].set_title('Model F1-Score', fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('F1-Score (%)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Combined metrics
    axes[1, 1].plot(epochs, np.array(history_train['acc'])*100, 'b-', label='Train Acc', linewidth=2)
    axes[1, 1].plot(epochs, np.array(history_val['acc'])*100, 'r-', label='Val Acc', linewidth=2)
    axes[1, 1].plot(epochs, np.array(history_train['f1-score'])*100, 'b--', label='Train F1', linewidth=2)
    axes[1, 1].plot(epochs, np.array(history_val['f1-score'])*100, 'r--', label='Val F1', linewidth=2)
    axes[1, 1].set_title('Accuracy vs F1-Score', fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Percentage (%)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot
    plot_file = os.path.join(save_dir, f"training_plots_client_{client_id}_round_{round_num}_{timestamp}.png")
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Training plots saved to: {plot_file}")

def save_test_results(test_loss, accuracy, total_samples, classification_rep, client_id, round_num, save_dir="./metrics"):
    """
    Save test results to text file
    """
    os.makedirs(save_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    test_file = os.path.join(save_dir, f"test_results_client_{client_id}_round_{round_num}_{timestamp}.txt")
    
    with open(test_file, 'w') as f:
        f.write(f"Test Results for Client {client_id} - Round {round_num}\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write("="*50 + "\n\n")
        
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Test Accuracy: {accuracy:.2f}%\n")
        f.write(f"Total Test Samples: {total_samples}\n\n")
        
        f.write("Detailed Classification Report:\n")
        f.write("-"*30 + "\n")
        f.write(classification_rep)
    
    print(f"Test results saved to: {test_file}")
    return test_file

# load_model represents the function that loads the model from the previous round, it wikk return the model and a boolean value that indicates if the model was loaded successfully
def load_model(model, device, count_fl_round, model_path, fl_type):
    net = model.to(device)
    ## case first round of clients, load empy model
    if count_fl_round == 1:
        print("for the first round, using model is empty")
        return net, True
    ## case load global weights (another round)
    else:
        if os.path.exists(model_path) and os.path.isdir(model_path):
            if fl_type == "cen":
                matching_files = glob.glob(os.path.join(model_path, global_model_pattern))
            else:
                matching_files = glob.glob(os.path.join(model_path, decen_model_pattern))

            if matching_files:
                file_to_open = matching_files[0]
                try:
                    # Load with appropriate device mapping to handle models saved on different devices
                    state_dict = torch.load(file_to_open, map_location=device)
                    net.load_state_dict(state_dict)
                    
                    # Todo: check about input size, should it dynamically config?
                    print(summary_info(net, input_size = (32, 3, 32, 32))) # (batchsize,channel,width,height)
                    net = net.to(device)
                    print(f"Model successfully loaded from {file_to_open} to {device}")
                except Exception as e:
                    print(f"Error loading model from {file_to_open}: {str(e)}")
                    return None, False

                # Remove all matching files
                if fl_type == "decen":
                    for f in matching_files:
                        try:
                            os.remove(f)
                            print(f"Deleted temp aggregated model file: {f}")
                        except Exception as e:
                            print(f"Failed to delete {f}: {e}")
                    
                return net, True
            
        return None, False

# train represents the function that trains the model on the local client
def train(net, trainloader, valloader, local_epochs, device, patience=5, client_id=None, round_num=None):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=1e-2, momentum=0.9)

    history_train = {'loss':np.zeros(local_epochs), 'acc':np.zeros(local_epochs), 'f1-score':np.zeros(local_epochs)}
    history_val = {'loss':np.zeros(local_epochs), 'acc':np.zeros(local_epochs), 'f1-score':np.zeros(local_epochs)}
    min_val_loss = 1e10
    patience_counter = 0

    for epoch in range(local_epochs):
        print(f'epoch {epoch + 1} \nTraining ...')
        y_predict = list()
        y_labels = list()
        training_loss = 0.0
        n = 0
        net.train()
        for data in tqdm(trainloader):
            inputs, labels = data
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = net(inputs) 
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            training_loss += loss.item()
            n+=1

            y_labels += list(labels.cpu().numpy())
            y_predict += list(outputs.argmax(dim=1).cpu().numpy())

        # print statistics
        report = classification_report(y_labels, y_predict, digits=4, output_dict=True, zero_division=0)
        acc = report["accuracy"]
        f1 = report["weighted avg"]["f1-score"]
        support = report["weighted avg"]["support"]
        training_loss /= n
        print(f"training loss: {training_loss:.4}, acc: {acc*100:.4}%, f1-score: {f1*100:.4}%, support: {support}" )
        history_train['loss'][epoch] = training_loss
        history_train['acc'][epoch] = acc
        history_train['f1-score'][epoch] = f1

        print('validating ...')
        net.eval()
        y_predict = list()
        y_labels = list()
        validation_loss = 0.0
        n = 0
        with torch.no_grad():
            for data in tqdm(valloader):
                inputs, labels = data
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = net(inputs)
                loss = criterion(outputs, labels)
                validation_loss += loss.item()

                y_labels += list(labels.cpu().numpy())
                y_predict += list(outputs.argmax(dim=1).cpu().numpy())
                n+=1

        # print statistics
        report = classification_report(y_labels, y_predict, digits = 4, output_dict = True)
        acc = report["accuracy"]
        f1 = report["weighted avg"]["f1-score"]
        support = report["weighted avg"]["support"]
        validation_loss /= n
        print(f"validation loss: {validation_loss:.4}, acc: {acc*100:.4}%, f1-score: {f1*100:.4}%, support: {support}" )
        history_val['loss'][epoch] = validation_loss
        history_val['acc'][epoch] = acc
        history_val['f1-score'][epoch] = f1

        #save min validation loss
        if validation_loss < min_val_loss:
            # torch.save(net.state_dict(), MODE_PATH)
            min_val_loss = validation_loss
            patience_counter = 0
        else:
            patience_counter += 1
            print(f'No improvement for {patience_counter} epoch(s)')

        if patience_counter >= patience:
            print(f"Early stopping triggered after {epoch+1} epochs.")
            break

    print('Finished Training')
    
    # Save training metrics if client_id and round_num are provided
    if client_id is not None and round_num is not None:
        save_training_metrics(history_train, history_val, client_id, round_num)

    return net, criterion

# test represents the function that tests the model on the local client
def test(net, testloader, criterion, device, client_id=None, round_num=None):
    print('testing ...')
    y_predict = list()
    y_labels = list()
    test_loss = 0.0
    n = 0

    with torch.no_grad():
        for data in tqdm(testloader):
            inputs, labels = data
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = net(inputs)
            loss = criterion(outputs, labels)
            test_loss += loss.item()

            y_labels += list(labels.cpu().numpy())
            y_predict += list(outputs.argmax(dim=1).cpu().numpy())
            n += 1

        # Compute test loss
        test_loss /= n
        print(f"testing loss: {test_loss:.4}" )

        # Compute accuracy
        accuracy = accuracy_score(y_labels, y_predict) * 100
        print(f"Accuracy: {accuracy:.2f}%")

        # Print classification report
        report = classification_report(y_labels, y_predict, digits=4)
        print(report)
        
        # Save test results if client_id and round_num are provided
        if client_id is not None and round_num is not None:
            save_test_results(test_loss, accuracy, len(testloader.dataset), report, client_id, round_num)

        return test_loss, accuracy, len(testloader.dataset)
    
def save_model(net, model_path, client_id):
    current_datetime = datetime.now()
    timestamp = current_datetime.strftime("%Y-%m-%d %H:%M:%S")
    file_path = os.path.join(model_path, f'{timestamp}-weight-client-{client_id}.pth')
    
    try:
        # Save with CPU as the target device to ensure compatibility
        device_cpu = torch.device('cpu')
        cpu_state_dict = {k: v.to(device_cpu) for k, v in net.state_dict().items()}
        torch.save(cpu_state_dict, file_path)
        print(f"Model saved to {file_path} (device-agnostic format)")
        # Return just the filename, not the full path
        return os.path.basename(file_path)
    except Exception as e:
        print(f"Error saving model to {file_path}: {str(e)}")
        return None

def agg_fed_avg(local_models: list, model, model_path: str, fl_type: str):
    """
    Perform FedAvg aggregation on the local models.
    """
    # Detect device
    device = next(model.parameters()).device
    print(f"Aggregating models on device: {device}")
    
    global_model = copy.deepcopy(model)
    success_count = 0
    
    for weight_file in local_models:
        try:
            client_model = copy.deepcopy(model)
            # Use map_location to ensure tensors are loaded to the correct device
            state_dict = torch.load(os.path.join(model_path, weight_file), map_location=device)
            client_model.load_state_dict(state_dict)

            # Add parameters to global model
            for global_param, client_param in zip(global_model.parameters(), client_model.parameters()):
                global_param.data += client_param.data
                
            success_count += 1
            print(f"Successfully loaded and added model from {weight_file}")
        except Exception as e:
            print(f"Error loading model from {weight_file}: {str(e)}")
            continue

    # Check if we loaded any models successfully
    if success_count == 0:
        print("No models were successfully loaded for aggregation")
        return None
        
    # Average the parameters
    for global_param in global_model.parameters():
        global_param.data /= success_count
    
    print(f"Successfully aggregated {success_count} models out of {len(local_models)} total")

    current_datetime = datetime.now()
    timestamp = current_datetime.strftime("%Y-%m-%d %H:%M:%S")

    if fl_type == "cen":
        new_weight_file = f'{timestamp}-global_weight.pth'
    else:
        new_weight_file = f'{timestamp}-decen_merged_weight.pth'
    
    file_path = os.path.join(model_path, new_weight_file)
    
    try:
        # Convert model to CPU before saving to ensure device compatibility
        device_cpu = torch.device('cpu')
        cpu_state_dict = {k: v.to(device_cpu) for k, v in global_model.state_dict().items()}
        torch.save(cpu_state_dict, file_path)
        print(f"Aggregated model saved to {file_path} (device-agnostic format)")
    except Exception as e:
        print(f"Error saving aggregated model to {file_path}: {str(e)}")
        return None

    return new_weight_file
