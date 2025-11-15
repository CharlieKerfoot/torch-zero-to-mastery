import torch
import data_setup, engine, model_builder, utils
import argparse

from torchvision import transforms

parser = argparse.ArgumentParser()
# Hyperparameters
parser.add_argument("--num_epochs", type=int, default=5)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--hidden_units", type=int, default=10)
parser.add_argument("--learning_rate", type=int, default=0.001)
args=parser.parse_args()

train_dir = "data/pizza_steak_sushi/train"
test_dir = "data/pizza_steak_sushi/test"

device = 'mps' if torch.backends.mps.is_available() else 'cpu'

data_transform = transforms.Compose([
    transforms.Resize(size=(64,64)),
    transforms.ToTensor()
])

train_dataloader, test_dataloader, classes = data_setup.create_dataloaders(train_dir=train_dir, test_dir=test_dir, transform=data_transform, batch_size=args.batch_size)

model = model_builder.TinyVGG(input_shape=3, hidden_units=args.hidden_units, output_shape=len(classes)).to(device)

loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

engine.train(model=model, train_dataloader=train_dataloader, test_dataloader=test_dataloader, loss_fn=loss_fn, optimizer=optimizer, epochs=args.num_epochs, device=device)

utils.save_model(model, "models", "05-going_modular_model.pth")
