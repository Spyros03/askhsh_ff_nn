from time import time
from collections.abc import Callable
from typing import Literal

import torch
from torch.utils.data import Dataset, random_split, DataLoader
from torch_utils.models import Feed_Forward_NN
from torch_utils.nn_components import Dense
from torch_utils.fem_functional import train_model, test_model
from torch_utils.plots import epochs_error
import os

from settings import *

TOTAL_DOFS = 98
SUPPORTED_DOFS = (0, 1, 13)

INPUT_LAYER_SIZE = 1
OUTPUT_LAYER_SIZE = 95
HIDDEN_LAYER_SIZE = 2048
N_HIDDEN_LAYERS = 16
NORMALIZATION = None
DROPOUT_RATE = 0

LEARNING_RATE = 1e-6
BATCH_SIZE = 32
N_EPOCHS = 800

class Gradually_Scaling_NN(torch.nn.Module):

    def __init__(self,
                 in_features: int,
                 out_features: int,
                 hidden_layer_size: int,
                 n_hidden_layers: int,
                 activation: Callable[[torch.Tensor], torch.Tensor] | None,
                 norm: Literal["layer", "batch"] | None = None,
                 dropout: float = 0.0) -> None:
        super().__init__()
        self._dense_1 = Dense(in_features,
                              8,
                              activation,
                              norm,
                              dropout)
        
        self._dense_2 = Dense(8,
                              16,
                              activation,
                              norm,
                              dropout)
        
        self._dense_3 = Dense(16,
                              32,
                              activation,
                              norm,
                              dropout)
        
        self._dense_4 = Dense(32,
                              64,
                              activation,
                              norm,
                              dropout)
        
        self._dense_5 = Dense(64,
                              out_features,
                              activation,
                              norm,
                              dropout)
    
    def forward(self, x):
        x = self._dense_1(x)
        x = self._dense_2(x)
        x = self._dense_3(x)
        x = self._dense_4(x)
        x = self._dense_5(x)
        return x


def create_model():

    device = torch.device(
        "cuda") if torch.cuda.is_available() else torch.device("cpu")
    
    disp_data = torch.load(
        "./data/displacements8192.dat").transpose(0, 1).to(torch.float32)
    young_data = torch.load(
        "./data/E_samples8192.dat").to(torch.float32).unsqueeze(1)
    
    torch.manual_seed(151927)
    
    total_dofs = set(range(TOTAL_DOFS))
    supported_dofs = set((SUPPORTED_DOFS))
    free_dofs = sorted(total_dofs - supported_dofs)

    disp_data = disp_data[:, free_dofs]

    input_mean, input_std = torch.std_mean(young_data, 0, keepdim=True)
    young_data = (young_data - input_mean) / input_std
    # torch.save(input_mean, "./norm_params/input_mean.pt")
    # torch.save(input_std, "./norm_params/input_std.pt")

    # young_data = young_data / 1e6
 
    output_mean, output_std = torch.std_mean(disp_data, 0, keepdim=True)
    disp_data = (disp_data - output_mean) / output_std
    torch.save(output_mean, "./norm_params/output_mean.pt")
    torch.save(output_std, "./norm_params/output_std.pt")

    # disp_data = disp_data / 1e-6

    total_data = torch.utils.data.TensorDataset(young_data, disp_data)

    n_total_data = len(total_data)
    
    train_ds, val_ds, test_ds = random_split(
        total_data, lengths=[int(n_total_data*0.7) + 1,
                             int(n_total_data*0.1),
                             int(n_total_data*0.2)]
                            )
    
    train_dl = DataLoader(train_ds, BATCH_SIZE, True)
    val_dl = DataLoader(val_ds, BATCH_SIZE)
    test_dl = DataLoader(test_ds, BATCH_SIZE)

    # model = Feed_Forward_NN(INPUT_LAYER_SIZE,
    #                         OUTPUT_LAYER_SIZE,
    #                         HIDDEN_LAYER_SIZE,
    #                         N_HIDDEN_LAYERS,
    #                         torch.nn.functional.relu,
    #                         NORMALIZATION,
    #                         DROPOUT_RATE)
    model = Gradually_Scaling_NN(INPUT_LAYER_SIZE,
                                 OUTPUT_LAYER_SIZE,
                                 HIDDEN_LAYER_SIZE,
                                 N_HIDDEN_LAYERS,
                                 torch.nn.functional.relu,
                                 NORMALIZATION,
                                 DROPOUT_RATE)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), LEARNING_RATE)
    cost_fn = torch.nn.MSELoss()

    start_time = time()
    
    train_error, val_error = train_model(model,
                                         optimizer,
                                         cost_fn,
                                         train_dl,
                                         val_dl,
                                         N_EPOCHS,
                                         device)
    
    total_train_time = time() - start_time
    
    test_error = test_model(model, cost_fn,
                            test_dl, device)
    
    print(f"\nTotal time in training: {int(total_train_time//60):2d}:{total_train_time%60:.4f}")

    try:
        os.mkdir(f"./plots/{MODEL_NAME}")
    except FileExistsError:
        pass

    epochs_error([("train_error", train_error, "b"),
                  ("val_error", val_error, "r")],
                  f"./plots/{MODEL_NAME}/error_per_epoch.png")

    torch.save({
        "model_state_dict": model.state_dict(),
        "model_params": {
            "in_features": INPUT_LAYER_SIZE,
            "out_features": OUTPUT_LAYER_SIZE,
            "hidden_layer_size": HIDDEN_LAYER_SIZE,
            "n_hidden_layers": N_HIDDEN_LAYERS,
            "activation": torch.nn.functional.relu,
            "norm": NORMALIZATION,
            "dropout": DROPOUT_RATE
        }
    }, f"./models/{MODEL_NAME}.pt")

  
    torch.save(test_ds, "./test_dataset.dat")
    
if __name__ == "__main__":
    create_model()
