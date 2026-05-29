import argparse
import copy
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
DEFAULT_CLASS_NAMES = ["SMD", "THD", "压接件", "结构件", "板材外观"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIGS = {
    "resnet18": {
        "builder": models.resnet18,
        "weights": models.ResNet18_Weights.DEFAULT,
        "head": "resnet",
    },
    "resnet50": {
        "builder": models.resnet50,
        "weights": models.ResNet50_Weights.DEFAULT,
        "head": "resnet",
    },
    "efficientnet_b0": {
        "builder": models.efficientnet_b0,
        "weights": models.EfficientNet_B0_Weights.DEFAULT,
        "head": "efficientnet",
    },
    "efficientnet_v2_s": {
        "builder": models.efficientnet_v2_s,
        "weights": models.EfficientNet_V2_S_Weights.DEFAULT,
        "head": "efficientnet",
    },
    "convnext_tiny": {
        "builder": models.convnext_tiny,
        "weights": models.ConvNeXt_Tiny_Weights.DEFAULT,
        "head": "convnext",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train a 5-class image classifier on the VLM dataset.")
    subparsers = parser.add_subparsers(dest="command")

    train_parser = subparsers.add_parser("train", help="Train a classifier.")
    train_parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT)
    train_parser.add_argument("--class-names", nargs="+", default=DEFAULT_CLASS_NAMES)
    train_parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "classification" / "top5_cnn_baseline",
    )
    train_parser.add_argument("--arch", default="resnet18", choices=sorted(MODEL_CONFIGS))
    train_parser.add_argument("--image-size", type=int, default=224)
    train_parser.add_argument("--batch-size", type=int, default=8)
    train_parser.add_argument("--epochs", type=int, default=30)
    train_parser.add_argument("--freeze-backbone", action="store_true")
    train_parser.add_argument("--freeze-epochs", type=int, default=3)
    train_parser.add_argument("--lr", type=float, default=1e-3)
    train_parser.add_argument("--finetune-lr", type=float, default=1e-4)
    train_parser.add_argument("--weight-decay", type=float, default=1e-4)
    train_parser.add_argument("--val-ratio", type=float, default=0.2)
    train_parser.add_argument("--label-smoothing", type=float, default=0.1)
    train_parser.add_argument("--patience", type=int, default=8)
    train_parser.add_argument("--num-workers", type=int, default=0)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    train_parser.add_argument("--weights", default="default", choices=["default", "none"])
    train_parser.add_argument("--tta", default="none", choices=["none", "flips"])

    predict_parser = subparsers.add_parser("predict", help="Predict one image or a directory of images.")
    predict_parser.add_argument("--checkpoint", type=Path, required=True)
    predict_parser.add_argument("--input", type=Path, required=True)
    predict_parser.add_argument("--output-json", type=Path, default=None)
    predict_parser.add_argument("--batch-size", type=int, default=16)
    predict_parser.add_argument("--num-workers", type=int, default=0)
    predict_parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    predict_parser.add_argument("--tta", default="none", choices=["none", "flips"])

    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg):
    if device_arg == "cuda":
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def list_images(root):
    images = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(path)
    return sorted(images)


def collect_samples(data_root, class_names):
    class_dirs = []
    for class_name in class_names:
        class_dir = data_root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Class directory not found: {class_dir}")
        class_dirs.append(class_dir)

    samples = []
    counts = {}
    for label, class_dir in enumerate(class_dirs):
        images = list_images(class_dir)
        if not images:
            raise RuntimeError(f"No images found under {class_dir}")
        counts[class_dir.name] = len(images)
        for image_path in images:
            samples.append((image_path, label))
    return samples, counts


def stratified_split(samples, num_classes, val_ratio, seed):
    grouped = defaultdict(list)
    for sample in samples:
        grouped[sample[1]].append(sample)

    rng = random.Random(seed)
    train_samples = []
    val_samples = []
    for class_id in range(num_classes):
        class_samples = grouped[class_id]
        rng.shuffle(class_samples)
        if len(class_samples) <= 1 or val_ratio <= 0:
            val_count = 0
        else:
            val_count = max(1, int(round(len(class_samples) * val_ratio)))
            val_count = min(val_count, len(class_samples) - 1)
        val_samples.extend(class_samples[:val_count])
        train_samples.extend(class_samples[val_count:])
    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    return train_samples, val_samples


class ImageClassificationDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)
        return image, label, str(image_path)


class PredictionDataset(Dataset):
    def __init__(self, image_paths, transform):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)
        return image, str(image_path)


def build_transforms(image_size):
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.65, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def build_model(num_classes, arch, weights_mode):
    config = MODEL_CONFIGS[arch]
    used_weights = "none"
    try:
        if weights_mode == "default":
            weights = config["weights"]
            model = config["builder"](weights=weights)
            used_weights = "default"
        else:
            model = config["builder"](weights=None)
    except Exception as exc:
        print(f"Warning: failed to load pretrained weights ({exc}). Falling back to randomly initialized weights.")
        model = config["builder"](weights=None)

    if config["head"] == "resnet":
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, num_classes),
        )
    elif config["head"] == "efficientnet":
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, num_classes),
        )
    elif config["head"] == "convnext":
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported head type: {config['head']}")
    return model, used_weights


def set_backbone_trainable(model, trainable):
    for name, parameter in model.named_parameters():
        if name.startswith("fc.") or name.startswith("classifier."):
            parameter.requires_grad = True
        else:
            parameter.requires_grad = trainable


def create_optimizer(model, lr, weight_decay):
    params = [param for param in model.parameters() if param.requires_grad]
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def compute_class_weights(samples, num_classes):
    counts = Counter(label for _, label in samples)
    total = sum(counts.values())
    weights = []
    for class_id in range(num_classes):
        count = counts[class_id]
        weights.append(total / (num_classes * count))
    return torch.tensor(weights, dtype=torch.float32)


def forward_with_tta(model, inputs, tta_mode):
    if tta_mode == "none":
        return model(inputs)
    if tta_mode == "flips":
        variants = [
            inputs,
            torch.flip(inputs, dims=[3]),
            torch.flip(inputs, dims=[2]),
            torch.flip(inputs, dims=[2, 3]),
        ]
        logits = [model(variant) for variant in variants]
        return torch.stack(logits, dim=0).mean(dim=0)
    raise ValueError(f"Unsupported TTA mode: {tta_mode}")


def run_epoch(model, loader, criterion, optimizer, device, training, tta_mode="none"):
    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_correct = 0
    total_count = 0
    all_labels = []
    all_predictions = []
    all_paths = []

    for batch in loader:
        inputs = batch[0].to(device)
        labels = batch[1].to(device)
        paths = batch[2]

        with torch.set_grad_enabled(training):
            logits = forward_with_tta(model, inputs, tta_mode if not training else "none")
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        predictions = logits.argmax(dim=1)
        total_loss += loss.item() * labels.size(0)
        total_correct += (predictions == labels).sum().item()
        total_count += labels.size(0)
        all_labels.extend(labels.detach().cpu().tolist())
        all_predictions.extend(predictions.detach().cpu().tolist())
        all_paths.extend(paths)

    average_loss = total_loss / max(total_count, 1)
    accuracy = total_correct / max(total_count, 1)
    return {
        "loss": average_loss,
        "accuracy": accuracy,
        "labels": all_labels,
        "predictions": all_predictions,
        "paths": all_paths,
    }


def per_class_accuracy(labels, predictions, class_names):
    per_class_total = Counter(labels)
    per_class_correct = Counter()
    for label, prediction in zip(labels, predictions):
        if label == prediction:
            per_class_correct[label] += 1

    result = {}
    for idx, class_name in enumerate(class_names):
        total = per_class_total[idx]
        result[class_name] = 0.0 if total == 0 else per_class_correct[idx] / total
    return result


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def train(args):
    seed_everything(args.seed)
    device = resolve_device(args.device)
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    samples, class_counts = collect_samples(data_root, args.class_names)
    class_names = list(args.class_names)
    train_samples, val_samples = stratified_split(samples, len(class_names), args.val_ratio, args.seed)
    if not train_samples:
        raise RuntimeError("Training split is empty. Lower --val-ratio or add more data.")

    train_transform, eval_transform = build_transforms(args.image_size)
    train_dataset = ImageClassificationDataset(train_samples, train_transform)
    val_dataset = ImageClassificationDataset(val_samples, eval_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model, used_weights = build_model(len(class_names), args.arch, args.weights)
    freeze_backbone = args.freeze_backbone
    if freeze_backbone and used_weights == "none":
        print("Warning: pretrained weights are unavailable, so backbone freezing is disabled.")
        freeze_backbone = False
    if freeze_backbone:
        set_backbone_trainable(model, trainable=False)
    model.to(device)

    optimizer = create_optimizer(model, args.lr, args.weight_decay)
    class_weights = compute_class_weights(train_samples, len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    best_state = None
    best_epoch = 0
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history = []
    unfroze_backbone = not freeze_backbone

    print(f"Device: {device}")
    print(f"Architecture: {args.arch}")
    print(f"Classes: {class_counts}")
    print(f"Train samples: {len(train_samples)}, Val samples: {len(val_samples)}")
    print(f"Using pretrained weights: {used_weights}")

    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        if freeze_backbone and not unfroze_backbone and epoch > args.freeze_epochs:
            set_backbone_trainable(model, trainable=True)
            optimizer = create_optimizer(model, args.finetune_lr, args.weight_decay)
            unfroze_backbone = True
            print(f"Epoch {epoch}: backbone unfrozen, fine-tune lr={args.finetune_lr}")

        train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, training=True)
        if val_samples:
            val_metrics = run_epoch(
                model,
                val_loader,
                criterion,
                optimizer=None,
                device=device,
                training=False,
                tta_mode=args.tta,
            )
        else:
            val_metrics = {"loss": 0.0, "accuracy": 0.0, "labels": [], "predictions": [], "paths": []}

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
        }
        history.append(epoch_record)
        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f}"
        )

        improved = False
        if val_samples:
            if val_metrics["accuracy"] > best_val_accuracy:
                improved = True
            elif val_metrics["accuracy"] == best_val_accuracy and val_metrics["loss"] < best_val_loss:
                improved = True
        else:
            if train_metrics["accuracy"] > best_val_accuracy:
                improved = True

        if improved:
            best_val_accuracy = val_metrics["accuracy"] if val_samples else train_metrics["accuracy"]
            best_val_loss = val_metrics["loss"] if val_samples else train_metrics["loss"]
            best_epoch = epoch
            best_state = {
                "model_state": copy.deepcopy(model.state_dict()),
                "class_names": class_names,
                "image_size": args.image_size,
                "weights_mode": used_weights,
                "arch": args.arch,
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping triggered after {epoch} epochs.")
                break

    total_seconds = time.time() - start_time
    if best_state is None:
        raise RuntimeError("Training finished without a checkpoint.")

    checkpoint_path = output_dir / "best.pt"
    torch.save(best_state, checkpoint_path)

    model.load_state_dict(best_state["model_state"])
    model.to(device)
    train_eval_dataset = ImageClassificationDataset(train_samples, eval_transform)
    train_eval_loader = DataLoader(
        train_eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    final_train_metrics = run_epoch(model, train_eval_loader, criterion, optimizer=None, device=device, training=False)
    final_val_metrics = (
        run_epoch(model, val_loader, criterion, optimizer=None, device=device, training=False, tta_mode=args.tta)
        if val_samples
        else None
    )

    metrics_payload = {
        "device": str(device),
        "class_names": class_names,
        "class_counts": class_counts,
        "train_size": len(train_samples),
        "val_size": len(val_samples),
        "arch": args.arch,
        "weights_mode_requested": args.weights,
        "weights_mode_used": used_weights,
        "freeze_backbone": freeze_backbone,
        "freeze_epochs": args.freeze_epochs,
        "tta": args.tta,
        "epochs_ran": len(history),
        "best_val_accuracy": best_val_accuracy,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "history": history,
        "train_metrics": {
            "loss": final_train_metrics["loss"],
            "accuracy": final_train_metrics["accuracy"],
            "per_class_accuracy": per_class_accuracy(
                final_train_metrics["labels"],
                final_train_metrics["predictions"],
                class_names,
            ),
        },
        "runtime_seconds": round(total_seconds, 2),
        "checkpoint": str(checkpoint_path),
    }
    if final_val_metrics is not None:
        metrics_payload["val_metrics"] = {
            "loss": final_val_metrics["loss"],
            "accuracy": final_val_metrics["accuracy"],
            "per_class_accuracy": per_class_accuracy(
                final_val_metrics["labels"],
                final_val_metrics["predictions"],
                class_names,
            ),
        }
        metrics_payload["val_misclassified"] = [
            {
                "path": path,
                "true_label": class_names[label],
                "predicted_label": class_names[prediction],
            }
            for path, label, prediction in zip(
                final_val_metrics["paths"],
                final_val_metrics["labels"],
                final_val_metrics["predictions"],
            )
            if label != prediction
        ]

    save_json(output_dir / "metrics.json", metrics_payload)
    save_json(output_dir / "labels.json", {"class_names": class_names})
    save_json(
        output_dir / "split.json",
        {
            "train": [{"path": str(path), "label": class_names[label]} for path, label in train_samples],
            "val": [{"path": str(path), "label": class_names[label]} for path, label in val_samples],
        },
    )

    print(f"Saved checkpoint to {checkpoint_path}")
    print(f"Saved metrics to {output_dir / 'metrics.json'}")


def load_checkpoint(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model, _ = build_model(len(checkpoint["class_names"]), checkpoint["arch"], weights_mode="none")
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    _, eval_transform = build_transforms(checkpoint["image_size"])
    return model, checkpoint["class_names"], eval_transform


def predict(args):
    device = resolve_device(args.device)
    checkpoint_path = args.checkpoint.resolve()
    input_path = args.input.resolve()
    model, class_names, eval_transform = load_checkpoint(checkpoint_path, device)

    if input_path.is_dir():
        image_paths = list_images(input_path)
    elif input_path.is_file() and input_path.suffix.lower() in IMAGE_EXTENSIONS:
        image_paths = [input_path]
    else:
        raise FileNotFoundError(f"No image input found at {input_path}")

    dataset = PredictionDataset(image_paths, eval_transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    results = []
    with torch.no_grad():
        for images, paths in loader:
            images = images.to(device)
            logits = forward_with_tta(model, images, args.tta)
            probabilities = torch.softmax(logits, dim=1)
            scores, labels = probabilities.max(dim=1)
            for path, score, label in zip(paths, scores.cpu().tolist(), labels.cpu().tolist()):
                result = {
                    "path": path,
                    "predicted_label": class_names[label],
                    "confidence": score,
                }
                results.append(result)
                print(f"{path} -> {result['predicted_label']} ({score:.4f})")

    if args.output_json is not None:
        save_json(args.output_json.resolve(), results)
        print(f"Saved predictions to {args.output_json.resolve()}")


def main():
    args = parse_args()
    if args.command == "train":
        train(args)
    elif args.command == "predict":
        predict(args)
    else:
        raise SystemExit("Please choose a subcommand: train or predict.")


if __name__ == "__main__":
    main()
