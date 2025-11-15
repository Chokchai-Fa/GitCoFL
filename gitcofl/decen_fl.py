from .core import FLClient
from .git_module import GitModule
import gitcofl.pytorch_connector as pytorch_connector
import torch
import uuid
import os
import random

class DecentralizedFL(FLClient):
    def __init__(self, repo_path, git_repo_url, git_email, access_token, model_library, model, fl_algorithm, train_loader, test_loader, val_loader, local_epochs, total_fl_rounds, sampling_no, interval=10, git_api_url=None):
        """
        Initializes decentralized federated learning.
        """
        super().__init__(interval=interval)
        self.repo_path = repo_path
        self.git_repo_url = git_repo_url
        self.git_email = git_email
        self.access_token = access_token
        self.git_api_url = git_api_url
        self.model_library = model_library
        self.model = model
        self.fl_algorithm = fl_algorithm
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.val_loader = val_loader
        self.local_epochs = local_epochs
        self.total_fl_rounds = total_fl_rounds
        self.git = GitModule(repo_path, git_repo_url, git_email, access_token, git_api_url)
        self.client_id = str(uuid.uuid4())[:10]
        self.client_branch = f"client_{self.client_id}"
        self.count_fl_round = 1
        self.weights_to_merge_round = 1 # Number of rounds of weights to merge (ex. for round2, merge from round1)
        self.client_weights = []
        self.new_global_weight = None
        self.sampling_no = sampling_no
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.known_weight_files = set()  # Track known files to detect new ones
        self.saved_weight_file = None  # Store the weight file name when saved

    def validate_parameter(self):
        pass

    def pull_global_weights(self):
        """Pulls global weights from peer repositories only if there are new files."""
        print('Checking for new client weights using API...')
        
        round_folder = f'round{self.weights_to_merge_round}'
        
        # Use API to check if there are enough weight files across all client branches
        # without downloading them
        print(f"Fetching all branches and checking '{round_folder}' folder for weight files...")
        branch_file_counts, total_unique_files = self.git.count_files_across_client_branches(round_folder)
        
        print(f"\n📊 API Check Results:")
        print(f"   Files per branch: {branch_file_counts}")
        print(f"   Total unique files: {total_unique_files}")
        print(f"   Required for sampling: {self.sampling_no}\n")
        
        # Check if we have enough files to proceed
        if total_unique_files < self.sampling_no:
            print(f"⏸️  Insufficient weight files: found {total_unique_files}, need {self.sampling_no}")
            print(f"   Waiting for more clients to submit weights...\n")
            self.client_weights = []
            return
        
        # We have enough files, now sample branches and pull from git
        print(f"✅ Sufficient files detected. Sampling {self.sampling_no} branches...")
        available_branches = list(branch_file_counts.keys())
        sampled_branches = random.sample(available_branches, min(self.sampling_no, len(available_branches)))
        print(f"   Sampled branches: {sampled_branches}\n")
        
        self.client_weights = []
        self.git.pull_decentralized_weights(branch_merge_to=self.client_branch, branches_to_merge=sampled_branches, current_round=self.weights_to_merge_round)

        # After merging, verify we have the weight files locally
        round_path = os.path.join(self.repo_path, round_folder)
        try:
            if not os.path.exists(round_path):
                print(f"⚠️  Round folder not found: {round_path}")
                self.client_weights = []
                return
                
            weight_files = [file for file in os.listdir(round_path) if 'weight-client' in file]
            print(f"   Pulled {len(weight_files)} weight files locally (expected {self.sampling_no})")
            
            # Only proceed if we have enough weight files for sampling
            if len(weight_files) >= self.sampling_no:
                self.client_weights = weight_files[:self.sampling_no]  # Take only sampling_no files
                self.known_weight_files = set(self.client_weights)
                print(f"✅ Ready for aggregation with {len(self.client_weights)} sampled client weights\n")
            else:
                self.client_weights = []
                print(f"⚠️  Mismatch: API found {total_unique_files} but pull only got {len(weight_files)} locally")
                print(f"   Waiting for sync...\n")
                
        except Exception as e:
            print(f"❌ Error accessing round {self.weights_to_merge_round}: {str(e)}\n")
            self.client_weights = []
    
    def after_pull_global_weights(self):
        """After pulling global weights, aggregate the model weights to the local repository."""
        # Only proceed with aggregation if we have client weights to aggregate
        if self.client_weights:
            print(f"Proceeding with aggregation using {len(self.client_weights)} client weights.")
            self.aggregate()
        else:
            print("No client weights available for aggregation. Skipping aggregation step.")

    def push_local_weights(self):
        """Pushes local weights to peer repositories."""
        if self.saved_weight_file:
            # Push only the weight file that was just saved from training
            weight_file_path = os.path.join(f'round{self.count_fl_round}', self.saved_weight_file)
            self.git.push_local_weights(
                self.client_branch,
                weight_file_path,
                f'push local weight round {self.count_fl_round} from client {self.client_id}'
            )
            print(f"✅ Pushed training result: {self.saved_weight_file}")
            
            # No local reset here: `push_local_weights` aligns the local branch to origin
        else:
            print(f"⚠️  Warning: No weight file saved for this round")
        
        self.count_fl_round += 1
        self.weights_to_merge_round = self.count_fl_round - 1


    def load_weights(self):
        model_path = os.path.join(self.repo_path, f'round{self.weights_to_merge_round}')
        if self.model_library == "pytorch":
            self.net, is_loaded = pytorch_connector.load_model(self.model, self.device, self.count_fl_round, model_path, 'decen')
            return is_loaded
        else:
            self.raiseUnknownModelLibrary()

    def train(self):
        """Trains the model on the local client in a decentralized setup."""
        print("Training model locally in a decentralized setup...")
        if self.model_library == "pytorch":
            self.net = self.model.to(self.device)
            self.net, self.criterion = pytorch_connector.train(
                self.net,
                self.train_loader,
                self.val_loader,
                self.local_epochs,
                self.device,
                client_id=self.client_id,
                round_num=self.count_fl_round
            )
        else:
            self.raiseUnknownModelLibrary()

    def test(self):
        """Tests the model on the local client in a decentralized setup."""
        print("Testing model locally in a decentralized setup...")
        if self.model_library == "pytorch":
            pytorch_connector.test(self.net, self.test_loader, self.criterion, self.device,
                                 client_id=self.client_id, round_num=self.count_fl_round)
        else:
             self.raiseUnknownModelLibrary()

    def save_weight(self):
        """Saves the model weights to the local repository."""
        print("Saving model weights to local repository...")
        directory_path = f"{self.repo_path}/round{self.count_fl_round}"
        os.makedirs(directory_path, exist_ok=True)
        if self.model_library == "pytorch":
            self.saved_weight_file = pytorch_connector.save_model(self.net, directory_path, self.client_id)
            print("Saving model weight locally successfully...")
        else:
            self.raiseUnknownModelLibrary()

    def aggregate(self):
        """Aggregates weights on the central server."""
        print("Performing decentralized aggregation with peers.")
        if self.fl_algorithm == "FedAvg":
            self.aggregate_fed_avg()
        else:
            self.raiseUnknownFLAlgorithm()

    def aggregate_fed_avg(self):
        """Performs decentralized aggregation with peers."""
        print("Performing decentralized aggregation by fed avg algorithm...")
        
        # Check if we have client weights to aggregate
        if not self.client_weights:
            print("No client weights available for aggregation.")
            return
            
        # We should only reach here if we have sufficient weights
        if len(self.client_weights) < self.sampling_no:
            print(f"Error: Insufficient weights for aggregation ({len(self.client_weights)} < {self.sampling_no})")
            return
            
        # Sample the required number of weights
        sampled_weights = random.sample(self.client_weights, int(self.sampling_no))
        print(f"Aggregating {len(sampled_weights)} weight files from {len(self.client_weights)} available: {sampled_weights}")
        
        if self.model_library == "pytorch":
            round_path = os.path.join(self.repo_path, f'round{self.weights_to_merge_round}')
            self.new_global_weight = pytorch_connector.agg_fed_avg(sampled_weights, self.model, round_path, 'decen')
        else:
            self.raiseUnknownModelLibrary()
        
    def raiseUnknownModelLibrary(self):
        print(f"Unknown model library: {self.model_library}.")
        raise ValueError(f"Unknown model library: {self.model_library}.")
    
    def raiseUnknownFLAlgorithm(self):
        print(f"Unknown FL algorithm: {self.fl_algorithm}.")
        raise ValueError(f"Unknown FL algorithm: {self.fl_algorithm}.")
