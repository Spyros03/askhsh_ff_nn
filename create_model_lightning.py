from time import time
from collections.abc import Callable
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset, random_split, DataLoader
from torch_utils.models import Feed_Forward_NN
from torch_utils.nn_components import Dense
from torch_utils.fem_functional import train_model, test_model
from torch_utils.plots import epochs_error
from lightning import Trainer, LightningModule, seed_everything
import os

from settings import *

TOTAL_DOFS = 98
SUPPORTED_DOFS = (0, 1, 13)

INPUT_LAYER_SIZE = 1
OUTPUT_LAYER_SIZE = 95
HIDDEN_LAYER_SIZE = 128
N_HIDDEN_LAYERS = 4
NORMALIZATION = None
DROPOUT_RATE = 0
RESIDUAL = True

LEARNING_RATE = 1e-5
BATCH_SIZE = 32
N_EPOCHS = 1000

class Fem_Lightning_Wrapper(LightningModule):

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self._model = model
        self._training_step_errors = []
        self._training_epoch_mean = []
        self._training_epoch_max = []
        self._validation_step_errors = []
        self._validation_epoch_mean = []
        self._validation_epoch_max = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._model(x)

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        X_input, y_true = batch
        y_pred = self._model(X_input)
        loss = torch.nn.functional.mse_loss(y_pred, y_true)
        self.log("train_loss", loss, on_step=True, on_epoch=True,
                 prog_bar=True, logger=True)
        self._training_step_errors.append(loss.item())
        return loss
    
    def on_train_epoch_end(self) -> None:
        all_preds = torch.tensor(self._training_step_errors)
        epoch_max = torch.max(all_preds)
        epoch_mean = torch.mean(all_preds)
        self.log("train_epoch_mean_loss", epoch_max)
        self.log("train_epoch_max_loss", epoch_mean)
        self._training_epoch_max.append(epoch_max)
        self._training_epoch_mean.append(epoch_mean)
        self._training_step_errors.clear()
    
    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> None:
        X_input, y_true = batch
        y_pred = self._model(X_input)
        loss = torch.nn.functional.mse_loss(y_pred, y_true)
        self.log("validation_loss", loss, on_epoch=True, logger=True, prog_bar=True)
        self._validation_step_errors.append(loss.item())
        
    def on_validation_epoch_end(self) -> None:
        all_preds = torch.tensor(self._validation_step_errors)
        epoch_max = torch.max(all_preds)
        epoch_mean = torch.mean(all_preds)
        self.log("train_epoch_mean_loss", epoch_max)
        self.log("train_epoch_max_loss", epoch_mean)
        self._validation_epoch_max.append(epoch_max)
        self._validation_epoch_mean.append(epoch_mean)
        self._validation_step_errors.clear()
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=LEARNING_RATE)
        scheduler = {
            'scheduler': torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=0.1,
                patience=10
            ),
            'monitor': 'validation_loss',
            'interval': 'epoch',
            'frequency': 1
        }
        return {'optimizer': optimizer, 'lr_scheduler': scheduler}
    
    @property
    def training_epoch_mean(self):
        return self._training_epoch_mean
    
    @property
    def training_epoch_max(self):
        return self._training_epoch_max
    
    @property
    def validation_epoch_mean(self):
        return self._validation_epoch_mean
    
    @property
    def validation_epoch_max(self):
        return self._validation_epoch_max

def create_model_lightning():

    device = torch.device(
        "cuda") if torch.cuda.is_available() else torch.device("cpu")
    
    young_data = torch.from_numpy(
        np.load("./data/uniform_8192_200_220/young_data.npy")).to(torch.float32)
    disp_data = torch.from_numpy(
        np.load("./data/uniform_8192_200_220/disp_data.npy")).to(torch.float32)
    
    seed_everything(15127, workers=True)
    
    total_dofs = set(range(TOTAL_DOFS))
    supported_dofs = set((SUPPORTED_DOFS))
    free_dofs = sorted(total_dofs - supported_dofs)

    disp_data = disp_data[:, free_dofs]

    input_std, input_mean = torch.std_mean(young_data, 0, keepdim=True)
    young_data = (young_data - input_mean) / input_std
    torch.save(input_mean, "./norm_params/input_mean.pt")
    torch.save(input_std, "./norm_params/input_std.pt")
 
    output_std, output_mean = torch.std_mean(disp_data, 0, keepdim=True)
    disp_data = (disp_data - output_mean) / output_std
    torch.save(output_mean, "./norm_params/output_mean.pt")
    torch.save(output_std, "./norm_params/output_std.pt")

    # input_mean, input_std = torch.std_mean(young_data)
    # young_data = (young_data - input_mean) / input_std
 
    # output_mean, output_std = torch.std_mean(disp_data)
    # disp_data = (disp_data - output_mean) / output_std
    # torch.save(output_mean, "./norm_params/output_mean.pt")
    # torch.save(output_std, "./norm_params/output_std.pt")

    total_data = torch.utils.data.TensorDataset(young_data, disp_data)

    n_total_data = len(total_data)
    
    train_ds, val_ds, test_ds = random_split(
        total_data, lengths=[int(n_total_data*0.7) + 1,
                             int(n_total_data*0.1),
                             int(n_total_data*0.2)]
                            )
    
    train_dl = DataLoader(train_ds, BATCH_SIZE, True,
                           num_workers=8, persistent_workers=True)
    val_dl = DataLoader(val_ds, BATCH_SIZE,
                        num_workers=8, persistent_workers=True)
    test_dl = DataLoader(test_ds, BATCH_SIZE)

    model = Feed_Forward_NN(INPUT_LAYER_SIZE,
                            OUTPUT_LAYER_SIZE,
                            HIDDEN_LAYER_SIZE,
                            N_HIDDEN_LAYERS,
                            torch.nn.functional.gelu,
                            NORMALIZATION,
                            DROPOUT_RATE,
                            True)
    cost_fn = torch.nn.MSELoss()

    lightning_module = Fem_Lightning_Wrapper(model)
    trainer = Trainer(deterministic=True, accelerator="gpu",
                      max_epochs=N_EPOCHS, default_root_dir="./logs")

    start_time = time()
     
    trainer.fit(lightning_module, train_dl, val_dl)
    
    total_train_time = time() - start_time
    
    test_error = test_model(model, cost_fn,
                            test_dl, device)
    
    print(f"\nTotal time in training: {int(total_train_time//60):2d}:{total_train_time%60:.4f}")

    try:
        os.mkdir(f"./plots/{MODEL_NAME}")
    except FileExistsError:
        pass

    train_error = lightning_module.training_epoch_mean
    val_error = lightning_module.validation_epoch_mean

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
            "activation": torch.nn.functional.gelu,
            "norm": NORMALIZATION,
            "dropout": DROPOUT_RATE,
            "residual": RESIDUAL
        }
    }, f"./models/{MODEL_NAME}.pt")
  
    torch.save(test_ds, "./test_dataset.dat")
    
if __name__ == "__main__":
    create_model_lightning()
