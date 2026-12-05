from pathlib import Path
import time
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import get_datasets
from model import MakeupNet

# =========================
# 配置
# =========================
NUM_CLASSES, IMAGE_SIZE = 11, 256
BATCH_SIZE, EPOCHS, LEARNING_RATE = 8, 30, 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
BEST_MODEL_PATH = MODEL_DIR / "makeupnet.pth"
LOG_PATH = MODEL_DIR / "training_log.csv"

# =========================
# 损失函数与指标
# =========================
class DiceLoss(nn.Module):
    def __init__(self, num_classes=11):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, logits, targets):
        probs = torch.softmax(logits, dim=1)
        targets_onehot = F.one_hot(targets, self.num_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_onehot, dims)
        denominator = torch.sum(probs, dims) + torch.sum(targets_onehot, dims)
        dice = (2.0 * intersection + 1e-6) / (denominator + 1e-6)
        return 1.0 - dice[1:].mean()

def calc_metrics(confusion):
    confusion = confusion.float()
    intersection = torch.diag(confusion)
    target_sum, pred_sum = confusion.sum(dim=1), confusion.sum(dim=0)
    union = target_sum + pred_sum - intersection
    
    iou = intersection / (union + 1e-7)
    dice = (2 * intersection) / (target_sum + pred_sum + 1e-7)
    present = target_sum > 0
    
    miou = iou[present].mean().item()
    mean_dice = dice[present].mean().item()
    acc = (intersection.sum() / (confusion.sum() + 1e-7)).item()
    return acc, miou, mean_dice

def update_confusion(confusion, logits, masks):
    preds = torch.argmax(logits, dim=1).reshape(-1)
    masks = masks.reshape(-1)
    indices = masks * NUM_CLASSES + preds
    batch_confusion = torch.bincount(indices, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)
    return confusion + batch_confusion

# =========================
# 训练与验证
# =========================
def train_one_epoch(model, loader, optimizer, ce_loss, dice_loss, scaler, epoch):
    model.train()
    total_loss = 0.0
    for step, (images, masks) in enumerate(loader, 1):
        images, masks = images.to(DEVICE), masks.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        
        with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda")):
            outputs = model(images)
            loss = ce_loss(outputs, masks) + dice_loss(outputs, masks)
            
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
        
        # 单行刷新进度，不会刷屏
        if step % 10 == 0 or step == len(loader):
            print(f"\r  Epoch [{epoch}/{EPOCHS}] | Batch {step}/{len(loader)} | Loss: {loss.item():.4f}", end="", flush=True)
    print()
    return total_loss / max(len(loader), 1)

@torch.no_grad()
def validate(model, loader, ce_loss, dice_loss):
    model.eval()
    total_loss = 0.0
    confusion = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=DEVICE)
    
    for images, masks in loader:
        images, masks = images.to(DEVICE), masks.to(DEVICE)
        outputs = model(images)
        total_loss += (ce_loss(outputs, masks) + dice_loss(outputs, masks)).item()
        confusion = update_confusion(confusion, outputs, masks)
        
    acc, miou, mean_dice = calc_metrics(confusion)
    return total_loss / max(len(loader), 1), acc, miou, mean_dice

# =========================
# 主程序
# =========================
def main():
    print("=" * 70)
    print("🚀 MakeupNet Training (30 Epochs)")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    if DEVICE.type == "cuda": print("GPU:", torch.cuda.get_device_name(0))
    print(f"Image size: {IMAGE_SIZE} | Batch size: {BATCH_SIZE} | Epochs: {EPOCHS}")
    print(f"Log will be saved to: {LOG_PATH}")

    # 数据加载
    train_dataset, val_dataset = get_datasets()
    loader_args = {"batch_size": BATCH_SIZE, "num_workers": 0, "pin_memory": (DEVICE.type == "cuda")}
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_args)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_args)

    # 模型与优化器
    model = MakeupNet(num_classes=NUM_CLASSES).to(DEVICE)
    print(f"\n模型参数量：{sum(p.numel() for p in model.parameters()):,}")

    ce_loss = nn.CrossEntropyLoss()
    dice_loss = DiceLoss(NUM_CLASSES)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

    # 初始化 CSV 日志
    with open(LOG_PATH, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "Train Loss", "Val Loss", "Pixel Acc", "mIoU", "Mean Dice", "Time(s)", "LR", "Status"])

    best_miou = 0.0
    prev_val_loss = float('inf')
    
    # 记录所有 Epoch 的 mIoU 用于最终展示
    history = []

    # 打印终端表头
    print("\n" + "-" * 95)
    print(f"{'Epoch':^7} | {'Train Loss':^10} | {'Val Loss':^10} | {'Pixel Acc':^10} | {'mIoU':^8} | {'Mean Dice':^10} | {'Time':^7} | {'LR':^9} | {'Status'}")
    print("-" * 95)

    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()
        
        train_loss = train_one_epoch(model, train_loader, optimizer, ce_loss, dice_loss, scaler, epoch)
        val_loss, acc, miou, mean_dice = validate(model, val_loader, ce_loss, dice_loss)
        scheduler.step(miou)
        
        elapsed = time.time() - start_time
        lr = optimizer.param_groups[0]['lr']

        status = ""
        if miou > best_miou:
            best_miou = miou
            status = "⭐最佳"
            
            torch.save({
                "epoch": epoch, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_miou": best_miou, "num_classes": NUM_CLASSES, "image_size": IMAGE_SIZE
            }, BEST_MODEL_PATH)
            
        if val_loss > prev_val_loss and epoch > 5:
            status += " ⚠️过拟合?"
        prev_val_loss = val_loss

        # 打印到终端
        print(f"{epoch:^7d} | {train_loss:^10.4f} | {val_loss:^10.4f} | {acc:^10.4f} | {miou:^8.4f} | {mean_dice:^10.4f} | {elapsed:^6.1f}s | {lr:.6f} | {status}")
        print("-" * 95)

        # 追加写入 CSV
        with open(LOG_PATH, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, f"{train_loss:.4f}", f"{val_loss:.4f}", f"{acc:.4f}", f"{miou:.4f}", f"{mean_dice:.4f}", f"{elapsed:.1f}", f"{lr:.6f}", status])
            
        history.append((epoch, miou, val_loss))

    # =========================
    # 训练结束汇总报告
    # =========================
    print("\n" + "=" * 70)
    print("🏁 训练完成！汇总报告")
    print("=" * 70)
    print(f"最佳模型 mIoU: {best_miou:.4f}")
    print(f"模型保存路径: {BEST_MODEEL_PATH if 'BEST_MODEEL_PATH' in locals() else BEST_MODEL_PATH}")
    print(f"详细训练日志: {LOG_PATH}")
    
    # 打印最后 5 个 Epoch 的表现（防止终端被刷屏看不到）
    print("\n最后 5 轮的训练表现：")
    print(f"{'Epoch':^7} | {'mIoU':^8} | {'Val Loss':^10}")
    print("-" * 32)
    for ep, m_iou, v_loss in history[-5:]:
        print(f"{ep:^7d} | {m_iou:^8.4f} | {v_loss:^10.4f}")
    print("=" * 70)

if __name__ == "__main__":
    main()
