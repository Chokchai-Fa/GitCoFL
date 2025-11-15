import git
import os
import requests
import re

class GitModule:
    def __init__(self, repo_path: str, git_repo_url: str, git_email: str, access_token: str, git_api_url: str = None):
        """
        Initializes the GitCommunicate class for interacting with Git repositories.
        :param repo_path: Path to the local repository.
        :param git_repo_url: URL to the remote Git repository.
        :param access_token: Optional Git access token for authentication (if using HTTPS).
        :param git_api_url: Base URL for Git API (e.g., https://api.github.com)
        """
        self.repo_path = repo_path
        self.git_repo_url = git_repo_url
        self.git_email = git_email
        self.access_token = access_token
        self.git_api_url = git_api_url or "https://api.github.com"
        self.repo = self._get_or_clone_repo()
        
        # Parse owner and repo name from git_repo_url
        self.owner, self.repo_name = self._parse_repo_info()
    
    def _parse_repo_info(self):
        """
        Parse owner and repository name from git_repo_url.
        Supports formats like:
        - github.com/owner/repo.git
        - github.com/owner/repo
        """
        try:
            # Remove .git extension if present
            url = self.git_repo_url.replace('.git', '')
            # Extract owner and repo from pattern: .../owner/repo
            match = re.search(r'([^/]+)/([^/]+)/?$', url)
            if match:
                return match.group(1), match.group(2)
            else:
                print(f"Warning: Could not parse owner/repo from {self.git_repo_url}")
                return None, None
        except Exception as e:
            print(f"Error parsing repo info: {e}")
            return None, None
    
    def check_new_files_in_branch_folder(self, folder_path: str, branch: str, known_files: set = None):
        """
        Check if there are new files in a specific folder on a remote branch using API.
        
        :param folder_path: Path to folder in the repository (e.g., 'round1')
        :param branch: Branch name to check
        :param known_files: Set of known file names (optional)
        :return: tuple (has_new_files: bool, file_list: list, new_files: list)
        """
        if not self.owner or not self.repo_name:
            print("Cannot check API: owner/repo not parsed")
            return False, [], []
        
        try:
            # Construct API URL
            # GitHub: https://api.github.com/repos/{owner}/{repo}/contents/{path}?ref={branch}
            # Gitea: https://gitea.com/api/v1/repos/{owner}/{repo}/contents/{path}?ref={branch}
            
            if 'github.com' in self.git_api_url:
                url = f"{self.git_api_url}/repos/{self.owner}/{self.repo_name}/contents/{folder_path}"
            else:
                # Assume Gitea-style API
                url = f"{self.git_api_url}/api/v1/repos/{self.owner}/{self.repo_name}/contents/{folder_path}"
            
            params = {"ref": branch}
            headers = {"Authorization": f"token {self.access_token}"} if self.access_token else {}
            
            response = requests.get(url, params=params, headers=headers, timeout=10)
            
            if response.status_code == 404:
                # Folder doesn't exist on this branch yet
                print(f"Folder '{folder_path}' not found on branch '{branch}'")
                return False, [], []
            
            if response.status_code != 200:
                print(f"API request failed with status {response.status_code}: {response.text}")
                return False, [], []
            
            data = response.json()
            
            # Extract file names
            if isinstance(data, list):
                files = [item['name'] for item in data if item.get('type') == 'file']
            else:
                print(f"Unexpected API response format: {type(data)}")
                return False, [], []
            
            # Check for new files
            if known_files is None:
                # No known files, any files are considered new
                return len(files) > 0, files, files
            else:
                new_files = [f for f in files if f not in known_files]
                has_new = len(new_files) > 0
                return has_new, files, new_files
                
        except requests.exceptions.RequestException as e:
            print(f"API request error: {e}")
            return False, [], []
        except Exception as e:
            print(f"Error checking for new files via API: {e}")
            return False, [], []
    
    def count_files_across_client_branches(self, folder_path: str):
        """
        Count total weight files across all client branches in a specific folder.
        Excludes main/HEAD branches.
        
        :param folder_path: Path to folder in the repository (e.g., 'round1')
        :return: dict {branch_name: file_count}, total_count
        """
        if not self.owner or not self.repo_name:
            print("Cannot check API: owner/repo not parsed")
            return {}, 0
        
        exclude_branches = ['HEAD', 'main', 'master']
        branch_file_counts = {}
        total_files = []
        
        try:
            # First, fetch all remote branches to ensure we have the latest
            print("Fetching all remote branches...")
            self.repo.remotes.origin.fetch()
            
            # Get all remote branches
            remote_branches = [ref.name.replace('origin/', '') for ref in self.repo.remotes.origin.refs]
            print(f"Available remote branches: {remote_branches}")
            
            for branch in remote_branches:
                if branch in exclude_branches:
                    continue
                
                # Only check client branches
                if not branch.startswith('client_'):
                    continue
                
                print(f"Checking branch: {branch}")
                has_files, files, _ = self.check_new_files_in_branch_folder(folder_path, branch)
                if has_files:
                    branch_file_counts[branch] = len(files)
                    total_files.extend(files)
                    print(f"  Found {len(files)} files in {branch}: {files}")
            
            # Get unique file count (in case of duplicates)
            unique_files = set(total_files)
            
            print(f"Total unique files across all client branches: {len(unique_files)}")
            return branch_file_counts, len(unique_files)
            
        except Exception as e:
            print(f"Error counting files across branches: {e}")
            import traceback
            traceback.print_exc()
            return {}, 0

    def _get_or_clone_repo(self):
        
        # Parse owner and repo name from git_repo_url
        self.owner, self.repo_name = self._parse_repo_info()

    def _get_or_clone_repo(self):
        """
        Gets existing repo or clones a new one if it doesn't exist.
        
        Returns:
            git.Repo: Git repository object
        """
        try:
            # Try to get existing repo
            if os.path.exists(self.repo_path):
                return git.Repo(self.repo_path)
            
            # If path doesn't exist and we have a URL, clone it
            if self.git_repo_url:
                print(f"Cloning repository from {self.git_repo_url} to {self.repo_path}...")
                os.makedirs(self.repo_path, exist_ok=True)
                
                # Construct URL with access token if provided
                clone_url = (f"https://{self.access_token}@{self.git_repo_url}" 
                           if self.access_token else self.git_repo_url)
                repo = git.Repo.clone_from(clone_url, self.repo_path)
                repo.git.checkout('main')
                return repo
            
            # print(f"Initializing new repository at {self.repo_path}...")
            # os.makedirs(self.repo_path, exist_ok=True)
            # return git.Repo.init(self.repo_path)
            
        except git.exc.GitCommandError as e:
            print(f"Git command error: {e}")
            raise
        except Exception as e:
            print(f"Error initializing repository: {e}")
            raise

    def push_local_weights(self, branch_name: str, file: str, commit_message: str):
        """Pushes the local weights to the Git repository."""
        # Fetch latest remote refs
        try:
            self.repo.remotes.origin.fetch()
        except Exception:
            pass

        # Checkout (or create) the branch locally
        try:
            self.repo.git.checkout(branch_name)
        except Exception:
            self.repo.git.checkout('-b', branch_name)

        # If remote branch exists, hard-reset local branch to remote to remove any merged content
        try:
            self.repo.git.reset('--hard', f'origin/{branch_name}')
        except Exception:
            # Remote branch may not exist yet; continue
            pass

        # Set user info for commit
        self.repo.config_writer().set_value("user", "email", self.git_email).release()
        self.repo.config_writer().set_value("user", "name", "fl-client").release()

        # Stage only the specified file so other files from merges are not included
        self.repo.git.add(file)

        # Commit if there are staged changes
        try:
            self.repo.git.commit('-m', commit_message)
        except git.exc.GitCommandError as e:
            if 'nothing to commit' in str(e).lower():
                print('No changes to commit; skipping commit')
            else:
                raise

        # Push branch; set upstream if necessary
        try:
            self.repo.git.push('origin', branch_name)
        except git.exc.GitCommandError as e:
            if 'has no upstream branch' in str(e).lower():
                self.repo.git.push('--set-upstream', 'origin', branch_name)
            else:
                raise

        print("Push file successfully")



    def push_global_weights(self, branch_name: str, file: str, commit_message: str):
        """Pushes the global weights to the Git repository."""
        self._checkout_branch(branch_name)
        self.repo.config_writer().set_value("user", "email", self.git_email).release()
        self.repo.config_writer().set_value("user", "name", "fl-server").release()

        self.repo.git.add(file)
        self.repo.git.commit('-m', commit_message)
        self.repo.git.push('origin', branch_name)
        print("Push file successfully")

    def pull_global_weights(self, branch_name: str):
        """Pulls the global weights from the Git repository."""
        self.repo.remotes.origin.fetch()
        self.repo.git.checkout(branch_name)
        self.repo.git.merge('origin/main')
        print("Pull file successfully")

    def _checkout_branch(self, branch_name: str):
        """Checks out to the given branch, creating it if necessary."""
        if branch_name not in self.repo.git.branch():
            self.repo.git.branch(branch_name)
        self.repo.git.checkout(branch_name)

    # This method is used to pull local weights from the Git repository, using by centralliezed FL server
    def pull_local_weights(self, branch_merge_to: str):
        """Pulls the local weights from the Git repository.
        
        Used by Centralized FL to merge all client branches.
        
        :param branch_merge_to: Branch name to merge weights into (e.g., 'main')
        """
        self.repo.config_writer().set_value("user", "email", self.git_email).release()
        self.repo.config_writer().set_value("user", "name", "fl-server").release()

        self.repo.remotes.origin.fetch()

        # Check out to branch that want to merge weights from local branchs
        self.repo.git.checkout(branch_merge_to)

        # List all remote branches, including those that haven't been checked out locally
        remote_branches = [ref.name.split('/')[-1] for ref in self.repo.remotes.origin.refs]
        print(f"Remote branches: {remote_branches}")

        for b in remote_branches:
            if b != branch_merge_to:  # Avoid merging with the current branch itself
                try:
                    self.repo.git.merge(f'origin/{b}')  # Merge the remote branch into the current branch
                except git.exc.GitCommandError as e:
                    print(f"Merge conflict or issue with {b}: {e}")

        # Push to the remote, set the upstream branch if it doesn't exist
        origin = self.repo.remote(name='origin')
        try:
            origin.push()  # Attempt to push
        except git.exc.GitCommandError as e:
            if "has no upstream branch" in str(e):
                # Set the upstream for the branch and push again
                self.repo.git.push('--set-upstream', 'origin', branch_merge_to)
                origin.push()  # Push after setting upstream
            else:
                raise e

    def pull_decentralized_weights(self, branch_merge_to: str, branches_to_merge: list, current_round: int = None):
        """Pulls local weights from specified branches for decentralized FL.
        
        Used by Decentralized FL to merge sampled client branches for aggregation.
        
        :param branch_merge_to: Branch name to merge weights into
        :param branches_to_merge: List of specific branches to merge
        :param current_round: Current round number
        """
        self.repo.config_writer().set_value("user", "email", self.git_email).release()
        self.repo.config_writer().set_value("user", "name", "fl-client").release()

        self.repo.remotes.origin.fetch()
        self.repo.git.checkout(branch_merge_to)

        print(f"Merging sampled branches into {branch_merge_to}: {branches_to_merge}")

        # Instead of merging (which can fail when untracked files exist and may create merge commits),
        # fetch specific weight files from each remote branch into the working tree by checking out
        # `origin/<branch>:round{N}/<file>` paths. This avoids merge commits and avoids overwriting
        # untracked files: if a local file already exists, we skip it.
        for b in branches_to_merge:
            if b == branch_merge_to:
                continue

            try:
                # List files under the round folder on the remote branch
                round_path = f'round{current_round}' if current_round is not None else None
                if not round_path:
                    print(f"No round specified for pulling from {b}; skipping")
                    continue

                try:
                    # List files in the remote branch's round folder
                    ls_output = self.repo.git.ls_tree('-r', '--name-only', f'origin/{b}', round_path)
                except Exception:
                    ls_output = ''

                remote_files = [p for p in ls_output.splitlines() if p.startswith(f'{round_path}/')]

                if not remote_files:
                    print(f"No files found in {round_path} on {b}")
                    continue

                for remote_path in remote_files:
                    filename = os.path.basename(remote_path)
                    if 'weight-client' not in filename:
                        continue

                    local_file_path = os.path.join(self.repo_path, remote_path)
                    if os.path.exists(local_file_path):
                        print(f"File already exists locally, skipping: {local_file_path}")
                        continue

                    try:
                        # Checkout the specific file from the remote branch into the working tree
                        self.repo.git.checkout(f'origin/{b}', '--', remote_path)
                        print(f"✅ Checked out {remote_path} from {b}")
                    except git.exc.GitCommandError as e:
                        print(f"❌ Could not checkout {remote_path} from {b}: {e}")
                    except Exception as e:
                        print(f"❌ Error checking out {remote_path} from {b}: {e}")

            except Exception as e:
                print(f"❌ Error processing branch {b}: {e}")