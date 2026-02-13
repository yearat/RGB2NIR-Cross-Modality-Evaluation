import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchmetrics.functional import structural_similarity_index_measure
import os
import sys
from datetime import datetime

# from arch.mirnetformer_DWSrcb import RGBSplitMIRNet
from mirnetv2_tuned_down import MIRNet_v2
from losses import CombinedLoss
from dataloader import create_dataloaders

import requests

def notify_discord(message, webhook_url):
    """Send a notification message to Discord via webhook."""
    data = {"content": message}
    try:
        response = requests.post(webhook_url, json=data)
        if response.status_code == 204:
            print("✅ Discord notification sent.")
        else:
            print(f"⚠️ Failed to send Discord message: {response.status_code}, {response.text}")
    except Exception as e:
        print(f"❌ Discord notification error: {e}")


# ================================================================
# Utility: Tee class to duplicate stdout to both terminal and file
# ================================================================
class Logger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a", buffering=1)  # line-buffered write
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    def close(self):
        self.log.close()
        sys.stdout = self.terminal


# ================================================================
# Metrics
# ================================================================
def calculate_psnr(img1, img2, max_pixel_value=1.0, gt_mean=False):
    if gt_mean:
        img1_gray = img1.mean(axis=1)
        img2_gray = img2.mean(axis=1)
        mean_restored = img1_gray.mean()
        mean_target = img2_gray.mean()
        img1 = torch.clamp(img1 * (mean_target / mean_restored), 0, 1)
    mse = F.mse_loss(img1, img2, reduction="mean")
    if mse == 0:
        return float("inf")
    psnr = 20 * torch.log10(max_pixel_value / torch.sqrt(mse))
    return psnr.item()


def calculate_ssim(img1, img2, max_pixel_value=1.0, gt_mean=False):
    if gt_mean:
        img1_gray = img1.mean(axis=1, keepdim=True)
        img2_gray = img2.mean(axis=1, keepdim=True)
        mean_restored = img1_gray.mean()
        mean_target = img2_gray.mean()
        img1 = torch.clamp(img1 * (mean_target / mean_restored), 0, 1)
    ssim_val = structural_similarity_index_measure(img1, img2, data_range=max_pixel_value)
    return ssim_val.item()


def validate(model, dataloader, device):
    model.eval()
    total_psnr, total_ssim = 0, 0
    with torch.no_grad():
        for low, high in dataloader:
            low, high = low.to(device), high.to(device)
            output = model(low)
            total_psnr += calculate_psnr(output, high)
            total_ssim += calculate_ssim(output, high)
    return total_psnr / len(dataloader), total_ssim / len(dataloader)


# ================================================================
# Training per dataset
# ================================================================
def train_single_dataset(dataset_name, num_epochs=500, learning_rate=2e-4, batch_size=4, crop_size=256):
    # === Setup directories ===
    os.makedirs("trained_weights", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    log_filename = f"logs/{dataset_name.lower()}_log.txt"
    sys.stdout = Logger(log_filename)

    print(f"\n{'=' * 60}")
    print(f"=== Training on {dataset_name.upper()} dataset ===")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'=' * 60}\n")

    # === Paths ===
    base_path = f"data/{dataset_name.capitalize()}"
    train_low = f"{base_path}/Train/RGB"
    train_high = f"{base_path}/Train/NIR"
    test_low = f"{base_path}/Test/RGB"
    test_high = f"{base_path}/Test/NIR"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # === Data loaders ===
    train_loader, test_loader = create_dataloaders(train_low, train_high, test_low, test_high,
                                                   crop_size=crop_size, batch_size=batch_size)
    print(f"Train loader size: {len(train_loader)}; Test loader size: {len(test_loader)}")

    # === Model setup ===
    model = MIRNet_v2().to(device)
    criterion = CombinedLoss(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
    scaler = torch.cuda.amp.GradScaler()

    best_psnr = 0
    print("Training started.\n")
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()

        avg_psnr, avg_ssim = validate(model, test_loader, device)
        print(f"[{dataset_name}] Epoch {epoch + 1}/{num_epochs} | "
              f"Loss: {train_loss / len(train_loader):.4f} | "
              f"PSNR: {avg_psnr:.4f} | SSIM: {avg_ssim:.4f}")
        scheduler.step()

        if avg_psnr > best_psnr:
            best_psnr = avg_psnr
            save_path = f"trained_weights/cross_modality_{dataset_name.lower()}.pth"
            torch.save(model.state_dict(), save_path)
            print(f"=> Saved best model for {dataset_name} with PSNR: {best_psnr:.4f}")

    print(f"\n=== Finished training {dataset_name.upper()} ===")
    # === Discord notification ===
    webhook_url = "https://discord.com/api/webhooks/"  # your webhook URL
    notify_discord(
        f"✅ Training completed for **{dataset_name.upper()}**!\n"
        f"Best PSNR: `{best_psnr:.4f}`\n"
        f"Logs saved to `{log_filename}`."
        , webhook_url
    )

    print(f"Best PSNR: {best_psnr:.4f}")
    print(f"Logs saved to: {log_filename}")
    print(f"{'=' * 60}\n")

    sys.stdout.close()  # restore normal stdout


# ================================================================
# Main
# ================================================================
def main():
    datasets = ["canola", "sen12ms", "joined"]
    for dataset in datasets:
        train_single_dataset(dataset)
    notify_discord("🎉 All dataset trainings completed successfully!", webhook_url = "https://discord.com/api/webhooks/")



if __name__ == "__main__":
    main()
