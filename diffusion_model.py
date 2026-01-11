import time
import random
import argparse
import torch
import torchvision
import numpy as np
import matplotlib.pyplot as plt
from typing import List
from jaxtyping import Float
from tqdm import tqdm

random.seed(1)


#MNIST dataset
# 1. converts image to pytorch. 2. normalizes the image to have pixel values between [-1, 1]

transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize((0.5,), (0.5,))
])


# downlaod the MNIST dataset and apply transform to each image

train_dataset = torchvision.datasets.MNIST('~/.pytorch/MNIST_data',
                                           download=True,
                                           train=True,
                                           transform=transform)

# create a dataloader object so we can load MNIST dataset in batches

train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=16, shuffle=False)

#view random images from the dataset (sanity check)

C: int = 1 #number of channles
W: int = 28 # width of image (pixels)
H: int = 28 # height of image (pixels)
image: Float[torch.Tensor, "1 28 28"] = train_dataset[0] [0]
label: int = train_dataset[0] [1]

print(f"Label: {label} | Channels: {image.shape[0]} | Height: {image.shape[1]}px | Width: {image.shape[2]}px")
plt.title(f"image of a {label}")
plt.show


T: int = 50 #number of total steps
betas: Float[np.ndarray, "T"] = torch.linspace(1e-4, 1e-1, T) #beta_t's
alphas: Float[np.ndarray, "T"] = 1 - betas #alpha_t's
alpha_bars: Float[torch.Tensor, "T"] = torch.Tensor(np.cumprod(alphas))  # alpha_bar_t's
sigmas: Float[torch.Tensor, "T"] = torch.sqrt(betas)  #sigma_t's


random_image_idx = int = random.randint(0, len(train_dataset)-1)
x_0: Float[torch.Tensor, "1 28 28"] = train_dataset[random_image_idx][0]


#show image
label: int = train_dataset[random_image_idx]
plt.imshow(x_0[0,:,:], cmap='gray')
plt.title(f'x_0')
plt.show()


# Sample random noise
# => e_0 ~ N(0, I)
epsilon_0: Float[torch.Tensor, "1 28 28"] = torch.randn(x_0.shape)

# Add noise to image
# => q(x_1 | x_0) = N(x_1; sqrt(1 - beta_1) * x_0, beta_1 * I)
beta_1 = 0.01
x_1: Float[torch.Tensor, "1 28 28"] = np.sqrt(1 - beta_1) * x_0 + np.sqrt(beta_1) * epsilon_0


# Function to show an image
def show_grid(imgs: List[np.ndarray], title=""):
    fig, ax = plt.subplots()
    imgs = [ (img - img.min()) / (img.max() - img.min()) for img in imgs ] # Normalize to [0, 1] for imshow()
    img = torchvision.utils.make_grid(imgs, padding=1, pad_value=1).numpy()
    ax.set_title(title)
    ax.imshow(np.transpose(img, (1, 2, 0)), cmap='gray')
    ax.set(xticks=[], yticks=[])
    plt.show()

show_grid([x_0, x_1], title=f"One step of forward process")


x_ts: List[Float[torch.Tensor, "1 28 28"]] = [] # keep track of x_t's
x_t_1: Float[torch.Tensor, "1 28 28"] = x_0
for t in range(T):
    # => e ~ N(0, I)
    epsilon = torch.randn(x_0.shape)
    # => beta_t
    beta_t = betas[t]
    # => q(x_t | x_t_1) = N(x_t; sqrt(1 - beta_t) * x_t_1, beta_t * I)
    x_t = x_t_1 * np.sqrt(1 - beta_t) + epsilon * np.sqrt(beta_t)
    # Continue sampling
    x_ts.append(x_t)
    x_t_1 = x_t
# Show the original v. noised image
show_grid([x_0] + x_ts, title=f"Forward process with {T} steps")


# retrieve the relevant variables from our forward pass
x_1: Float[torch.Tensor, "1 28 28"] = x_1
epsilon_0: Float[torch.Tensor, "1 28 28"] = epsilon_0
alpha_1: float = 1 - beta_1
alpha_bar_1: float = alpha_1
sigma_1: float = np.sqrt(beta_1)
z_1: Float[torch.Tensor, "1 28 28"] = torch.zeros_like(x_0)




# Our diffusion "model" -- we'll circle back on this to get it to actually learn something
def model(x_t, t, true_epsilon, error_scale = 0):
    return true_epsilon + error_scale * torch.randn(x_t.shape)

# Our estimate for the noise (cheat by giving model true epsilon)
epsilon_theta: Float[torch.Tensor, "1 28 28"] = model(x_1, 1, epsilon_0, error_scale=0)

# Run the reverse process
# => x_t_1 = ....
x_0_hat: Float[torch.Tensor, "1 28 28"] = 1 / np.sqrt(alpha_1) * (x_1 - (1 - alpha_1) / np.sqrt(1 - alpha_bar_1) * epsilon_theta) + sigma_1 * z_1

show_grid([ x_0, x_0_hat], title="Original x_0 (left) v. Recovered x_0 (right)")



#hyperparams for the diffusion model

T: int = 50 # number of steps
betas: Float[np.ndarray, "T"] = torch.linspace (1e-4, 1e-1, T)
alphas: Float[np.ndarray, "T"] = 1 - betas
alpha_bars: Float[torch.Tensor, "T"] = torch.Tensor(np.cumprod(alphas))
sigmas: Float[torch.Tensor, "T"] = torch.sqrt(betas)

#general training

N_EPOCHS: int = 5
LOGGING_STEPS: int = 5

#setting up PixelCNN model

config = {
    'data': {
        'image_size': 28,
    },
    'model': {
        'type': "simple",
        'in_channels': 1,
        'out_ch': 1,
        'ch': 128,
        'ch_mult': [1, 2, 2,],
        'num_res_blocks': 2,
        'attn_resolutions': [1, ],
        'dropout': 0.1,
        'resamp_with_conv': True,
    },
    'diffusion': {
        'num_diffusion_timesteps': T,
    },
    'runner' : {
        'n_epochs' : N_EPOCHS,
        'logging_steps' : LOGGING_STEPS,
    }
}


def dict2namespace(config):
    namespace = argparse.Namespace
    for key, value in config.items():
        if isinstance(value, dict):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace
config = dict2namespace(config)

#creating the diffusion model

from model import Model
model = Model(config)
optimizer = torch.optim.Adam(model.parameter(), lr=2e-4)


# now we can start the training loop 


