import argparse
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim


def rush_hour_feature(hours_tensor: torch.Tensor, weekends_tensor: torch.Tensor) -> torch.Tensor:
    """Returns 1.0 for weekday rush hours ([08:00, 10:00) or [16:00, 19:00)), else 0.0."""
    is_morning_rush = (hours_tensor >= 8.0) & (hours_tensor < 10.0)
    is_evening_rush = (hours_tensor >= 16.0) & (hours_tensor < 19.0)
    is_weekday = weekends_tensor == 0
    return (is_weekday & (is_morning_rush | is_evening_rush)).float()


def prepare_data(df: pd.DataFrame):
    """Prepares standardized feature tensors, target tensors, and normalization statistics."""
    full_tensor = torch.tensor(df.values, dtype=torch.float32)

    raw_distances = full_tensor[:, 0]
    raw_hours = full_tensor[:, 1]
    raw_weekends = full_tensor[:, 2]
    raw_targets = full_tensor[:, 3]

    is_rush_hour = rush_hour_feature(raw_hours, raw_weekends)

    distances_col = raw_distances.unsqueeze(1)
    hours_col = raw_hours.unsqueeze(1)
    weekends_col = raw_weekends.unsqueeze(1)
    rush_hour_col = is_rush_hour.unsqueeze(1)

    dist_mean, dist_std = distances_col.mean(), distances_col.std()
    hours_mean, hours_std = hours_col.mean(), hours_col.std()

    distances_norm = (distances_col - dist_mean) / dist_std
    hours_norm = (hours_col - hours_mean) / hours_std

    features = torch.cat([distances_norm, hours_norm, weekends_col, rush_hour_col], dim=1)
    targets = raw_targets.unsqueeze(1)

    norm_stats = {
        "dist_mean": dist_mean.item(),
        "dist_std": dist_std.item(),
        "hours_mean": hours_mean.item(),
        "hours_std": hours_std.item(),
    }
    return features, targets, norm_stats


def init_model(lr: float = 0.01):
    """Initializes the 3-layer regression MLP, SGD optimizer, and MSE loss function."""
    torch.manual_seed(41)
    model = nn.Sequential(
        nn.Linear(4, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )
    optimizer = optim.SGD(model.parameters(), lr=lr)
    loss_function = nn.MSELoss()
    return model, optimizer, loss_function


def train_and_save(
    data_path: str = "./data_with_features.csv",
    output_path: str = "./delivery_time_model.pth",
    epochs: int = 30000,
    lr: float = 0.01,
):
    df = pd.read_csv(data_path)
    features, targets, norm_stats = prepare_data(df)
    model, optimizer, loss_function = init_model(lr=lr)

    for epoch in range(epochs):
        outputs = model(features)
        loss = loss_function(outputs, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 5000 == 0:
            print(f"Epoch [{epoch + 1:>5}/{epochs}] | MSE Loss: {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        preds = model(features)
        final_mse = nn.MSELoss()(preds, targets).item()
        final_mae = torch.abs(preds - targets).mean().item()

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "architecture": [4, 64, 32, 1],
            "norm_stats": norm_stats,
            "final_mse": final_mse,
            "final_mae": final_mae,
            "author": "Saif Ullah",
        },
        output_path,
    )
    print(f"\nSaved trained model checkpoint to: {output_path}")
    print(f"Final MSE: {final_mse:.4f} | Final MAE: {final_mae:.2f} minutes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train delivery time PyTorch MLP and export .pth checkpoint.")
    parser.add_argument("--data", type=str, default="./data_with_features.csv", help="Path to CSV dataset")
    parser.add_argument("--output", type=str, default="./delivery_time_model.pth", help="Output .pth checkpoint path")
    parser.add_argument("--epochs", type=int, default=30000, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate for SGD")
    args = parser.parse_args()

    train_and_save(args.data, args.output, args.epochs, args.lr)
