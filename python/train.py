import os
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# same random start every run, so results don't change
torch.manual_seed(0)

# images become 1x28x28 floats between 0 and 1
transform = transforms.ToTensor()
train_set = datasets.MNIST(root="data/downloads", train=True, download=True, transform=transform)
test_set = datasets.MNIST(root="data/downloads", train=False, download=True, transform=transform)

train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
test_loader = DataLoader(test_set, batch_size=1000)


class MnistNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = torch.flatten(x, 1)  # 28x28 -> 784, keeps the batch dim
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.fc2(x)
        return x


model = MnistNet()
loss_func = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# train
for epoch in range(3):
    for images, labels in train_loader:
        optimizer.zero_grad()  # clear corrections from the last batch
        scores = model(images)
        loss = loss_func(scores, labels)
        loss.backward()  # find which way each weight should move
        optimizer.step()  # move the weights
    print("epoch", epoch + 1, "loss", loss.item())

# test
correct = 0
with torch.no_grad():  # only answering here, no learning
    for images, labels in test_loader:
        guesses = model(images).argmax(1)  # highest of the 10 scores
        correct += (guesses == labels).sum().item()
print("accuracy", correct / len(test_set), f"({correct} / {len(test_set)})")

# save weights for the C++ side: raw float32, row by row
# fc1_weight [64, 784], fc1_bias [64], fc2_weight [10, 64], fc2_bias [10]
# weights are [out, in], same layout as w in matvec_f32
os.makedirs("data/weights", exist_ok=True)
model.fc1.weight.detach().numpy().astype("<f4").tofile("data/weights/fc1_weight.bin")
model.fc1.bias.detach().numpy().astype("<f4").tofile("data/weights/fc1_bias.bin")
model.fc2.weight.detach().numpy().astype("<f4").tofile("data/weights/fc2_weight.bin")
model.fc2.bias.detach().numpy().astype("<f4").tofile("data/weights/fc2_bias.bin")

# accuracy, so the C++ result can be compared with it
with open("data/weights/accuracy.txt", "w", newline="\n") as f:
    f.write(f"{correct} / {len(test_set)}\n")

# full test set for mnist_eval: raw bytes, 784 per image (0-255, NOT divided), 1 per label
# test_set.data is the raw uint8 [10000, 28, 28], before the ToTensor transform
os.makedirs("data/mnist", exist_ok=True)
test_set.data.reshape(-1, 784).numpy().astype("u1").tofile("data/mnist/test_images.bin")
test_set.targets.numpy().astype("u1").tofile("data/mnist/test_labels.bin")

# small sample kept in git, so CI can check that C++ matches Python exactly:
# the first 100 test images, their labels, and Python's own predicted digit for each
os.makedirs("data/sample", exist_ok=True)
sample_raw = test_set.data[:100]
sample_raw.reshape(-1, 784).numpy().astype("u1").tofile("data/sample/images.bin")
test_set.targets[:100].numpy().astype("u1").tofile("data/sample/labels.bin")
with torch.no_grad():
    sample_in = sample_raw.float() / 255.0  # same 0-1 scaling as training (ToTensor)
    sample_preds = model(sample_in).argmax(1)
sample_preds.numpy().astype("u1").tofile("data/sample/preds.bin")

for path in ["data/weights/fc1_weight.bin", "data/weights/fc1_bias.bin", "data/weights/fc2_weight.bin",
             "data/weights/fc2_bias.bin", "data/mnist/test_images.bin", "data/mnist/test_labels.bin",
             "data/sample/images.bin", "data/sample/labels.bin", "data/sample/preds.bin"]:
    print(path, os.path.getsize(path), "bytes")
