import argparse
import torch
import torch.nn as nn


def rush_hour_feature(hours_tensor: torch.Tensor, weekends_tensor: torch.Tensor) -> torch.Tensor:
    """Returns 1.0 for weekday rush hours ([08:00, 10:00) or [16:00, 19:00)), else 0.0."""
    is_morning_rush = (hours_tensor >= 8.0) & (hours_tensor < 10.0)
    is_evening_rush = (hours_tensor >= 16.0) & (hours_tensor < 19.0)
    is_weekday = weekends_tensor == 0
    return (is_weekday & (is_morning_rush | is_evening_rush)).float()


def build_model(architecture: list[int]) -> nn.Sequential:
    """Reconstructs the MLP architecture from checkpoint metadata."""
    layers = []
    for i in range(len(architecture) - 1):
        layers.append(nn.Linear(architecture[i], architecture[i + 1]))
        if i < len(architecture) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def predict_delivery_time(
    distance_miles: float,
    time_of_day_hours: float,
    is_weekend: int,
    checkpoint_path: str = "./delivery_time_model.pth",
) -> dict:
    """
    Validates inputs against service constraints, loads the saved PyTorch checkpoint,
    and returns the predicted delivery duration in minutes.
    """
    if not (0.0 < distance_miles <= 20.0):
        raise ValueError(f"distance_miles must be in (0, 20], got {distance_miles}")
    if not (8.0 < time_of_day_hours <= 20.0):
        raise ValueError(f"time_of_day_hours must be in (8.0, 20.0], got {time_of_day_hours}")
    if is_weekend not in (0, 1):
        raise ValueError(f"is_weekend must be 0 or 1, got {is_weekend}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint.get("architecture", [4, 64, 32, 1]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    stats = checkpoint["norm_stats"]
    distance_t = torch.tensor([distance_miles], dtype=torch.float32)
    hours_t = torch.tensor([time_of_day_hours], dtype=torch.float32)
    weekend_t = torch.tensor([float(is_weekend)], dtype=torch.float32)
    rush_t = rush_hour_feature(hours_t, weekend_t)

    dist_norm = (distance_t - stats["dist_mean"]) / stats["dist_std"]
    hours_norm = (hours_t - stats["hours_mean"]) / stats["hours_std"]

    features = torch.cat([
        dist_norm.unsqueeze(1),
        hours_norm.unsqueeze(1),
        weekend_t.unsqueeze(1),
        rush_t.unsqueeze(1),
    ], dim=1)

    with torch.no_grad():
        predicted_minutes = model(features).item()

    return {
        "distance_miles": distance_miles,
        "time_of_day_hours": time_of_day_hours,
        "is_weekend": bool(is_weekend),
        "is_rush_hour": bool(rush_t.item() == 1.0),
        "estimated_minutes": round(predicted_minutes, 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict courier delivery time using a trained PyTorch MLP.")
    parser.add_argument("--distance", type=float, default=12.5, help="Delivery distance in miles (0 < d <= 20)")
    parser.add_argument("--hour", type=float, default=17.5, help="Dispatch hour on 24h clock (8.0 < h <= 20.0)")
    parser.add_argument("--weekend", type=int, choices=[0, 1], default=0, help="1 for weekend, 0 for weekday")
    parser.add_argument("--checkpoint", type=str, default="./delivery_time_model.pth", help="Path to .pth checkpoint")
    args = parser.parse_args()

    result = predict_delivery_time(args.distance, args.hour, args.weekend, args.checkpoint)
    print(f"Distance:        {result['distance_miles']:.1f} miles")
    print(f"Dispatch Hour:   {result['time_of_day_hours']:.2f}")
    print(f"Weekend:         {'Yes' if result['is_weekend'] else 'No'}")
    print(f"Rush Hour:       {'Yes' if result['is_rush_hour'] else 'No'}")
    print(f"Estimated Time:  {result['estimated_minutes']:.2f} minutes")
