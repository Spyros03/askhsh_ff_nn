import os

import torch
from torch.utils.data import DataLoader
from torch_utils.models import Feed_Forward_NN
from torch_utils.plots import residual_plot, parity_plot
from torch_utils.fem_plots import (multi_histogram,
                                    fem_dofs_plot,
                                      fem_dofs_residuals_plot)

from settings import MODEL_NAME

def infer_model():
    device = torch.device(
        "cuda") if torch.cuda.is_available() else torch.device("cpu")

    test_dataset = torch.load("./test_dataset.dat", weights_only=False)
    checkpoint = torch.load(f"./models/{MODEL_NAME}.pt", weights_only=False)
    
    model = Feed_Forward_NN(**checkpoint["model_params"])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    x_test, y_true = test_dataset[:]

    with torch.no_grad():
        y_pred = model(x_test)

    output_mean = torch.load("./norm_params/output_mean.pt")
    output_std = torch.load("./norm_params/output_std.pt")
    input_mean = torch.load("./norm_params/input_mean.pt")
    input_std = torch.load("./norm_params/input_std.pt")

    y_true = y_true*output_std + output_mean
    y_pred = y_pred*output_std + output_mean

    # Plots
    try:
        os.mkdir(f"./plots/{MODEL_NAME}")
    except FileExistsError:
        pass

    parity_plot(y_pred, y_true, 
                f"displacements of {MODEL_NAME}",
                f"./plots/{MODEL_NAME}/parity_plots.png")

    residual_plot(y_pred, y_true, 
                  f"displacements of {MODEL_NAME}",
                  f"./plots/{MODEL_NAME}/residual_plot.png",
                  True)
    
    multi_histogram(y_pred, y_true, (1, 4),
                    True, f"./plots/{MODEL_NAME}/multi_histogram.png",
                    True)
    
    try:
        os.mkdir(f"./plots/{MODEL_NAME}/compare")
    except FileExistsError:
        pass


    n_samples = len(x_test)
    random_indices = torch.randint(0, n_samples, (5,))
    
    for idx in random_indices:
        pred_sample = y_pred[idx].cpu()
        true_sample = y_true[idx].cpu()
        young_modulus = (x_test[idx]*input_std+input_mean).cpu().item()
        
        sample_dir = f"./plots/{MODEL_NAME}/compare/sample_{idx}"
        try:
            os.mkdir(sample_dir)
        except FileExistsError:
            pass
        
        fem_dofs_plot(
            pred_sample,
            true_sample,
            f"DOFs Comparison (E={young_modulus:.2f}GPa)",
            f"{sample_dir}/dofs_plot.png"
        )
        
        fem_dofs_residuals_plot(
            pred_sample,
            true_sample,
            f"DOFs Residuals (E={young_modulus:.2f}GPa)",
            f"{sample_dir}/residuals_plot.png"
        )

if __name__ == "__main__":
    infer_model()


    