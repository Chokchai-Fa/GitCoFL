
import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn


def load_data_set(path: str):
    transform = transforms.Compose( # transform is from torchvision (only for image)
        [transforms.ToTensor(), # image to tensor --> divide by 255
        transforms.Resize((32, 32))])

    batch_size = 32

    trainvalset = torchvision.datasets.CIFAR10(root=path, train=True, download=False, transform=transform)
    trainset, valset = torch.utils.data.random_split(trainvalset, [40000, 10000])

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)
    valloader = torch.utils.data.DataLoader(valset, batch_size=batch_size, shuffle=False)

    testset = torchvision.datasets.CIFAR10(root=path, train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False)

    #classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

    trainset.__len__(), valset.__len__(), testset.__len__()

    return trainloader, testloader, valloader

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 16 x 16 x 16

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 32 x 8 x 8

            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, xb):
        return self.network(xb)