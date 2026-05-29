import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader
from torchvision import models

from train_top5_classifier import (
    DEFAULT_CLASS_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODEL_CONFIGS,
    ImageClassificationDataset,
    PredictionDataset,
    collect_samples,
    list_images,
    resolve_device,
    seed_everything,
    stratified_split,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description="Train a small-sample top-5 classifier from pretrained image embeddings.")
    subparsers = parser.add_subparsers(dest="command")

    train_parser = subparsers.add_parser("train", help="Train a feature classifier.")
    train_parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT)
    train_parser.add_argument("--class-names", nargs="+", default=DEFAULT_CLASS_NAMES)
    train_parser.add_argument("--feature-archs", nargs="+", default=["resnet18"])
    train_parser.add_argument("--classifier", default="logreg", choices=["logreg", "rbf-svm", "knn1", "knn3", "prototype"])
    train_parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "classification" / "top5_feature_classifier",
    )
    train_parser.add_argument("--image-size", type=int, default=224)
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--val-ratio", type=float, default=0.2)
    train_parser.add_argument("--num-workers", type=int, default=0)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    train_parser.add_argument("--tta", default="none", choices=["none", "flips"])
    train_parser.add_argument("--add-handcrafted", action="store_true")
    train_parser.add_argument("--disable-post-rules", action="store_true")

    predict_parser = subparsers.add_parser("predict", help="Predict with a saved feature classifier.")
    predict_parser.add_argument("--model-path", type=Path, required=True)
    predict_parser.add_argument("--input", type=Path, required=True)
    predict_parser.add_argument("--batch-size", type=int, default=16)
    predict_parser.add_argument("--num-workers", type=int, default=0)
    predict_parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    predict_parser.add_argument("--output-json", type=Path, default=None)

    return parser.parse_args()


def build_eval_transform(image_size):
    return models.ResNet18_Weights.DEFAULT.transforms(crop_size=image_size, resize_size=int(image_size * 1.14))


def build_feature_extractor(arch):
    config = MODEL_CONFIGS[arch]
    model = config["builder"](weights=config["weights"])
    if config["head"] == "resnet":
        model.fc = torch.nn.Identity()
    elif config["head"] in {"efficientnet", "convnext"}:
        model.classifier = torch.nn.Identity()
    else:
        raise ValueError(f"Unsupported head type: {config['head']}")
    model.eval()
    return model


def extract_embeddings(model, loader, device, tta):
    features = []
    labels = []
    paths = []
    with torch.no_grad():
        for batch in loader:
            images = batch[0].to(device)
            batch_labels = batch[1].numpy()
            batch_paths = batch[2]

            if tta == "flips":
                variants = [
                    images,
                    torch.flip(images, dims=[3]),
                    torch.flip(images, dims=[2]),
                    torch.flip(images, dims=[2, 3]),
                ]
                batch_features = [model(variant) for variant in variants]
                batch_features = torch.stack(batch_features, dim=0).mean(dim=0)
            else:
                batch_features = model(images)

            if batch_features.ndim > 2:
                batch_features = batch_features.flatten(1)
            features.append(batch_features.cpu().numpy())
            labels.append(batch_labels)
            paths.extend(batch_paths)

    return np.concatenate(features, axis=0), np.concatenate(labels, axis=0), paths


def build_embedding_matrix(archs, dataset, batch_size, num_workers, device, tta):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    feature_blocks = []
    labels = None
    paths = None
    for arch in archs:
        model = build_feature_extractor(arch).to(device)
        features, labels, paths = extract_embeddings(model, loader, device, tta)
        feature_blocks.append(features)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return np.concatenate(feature_blocks, axis=1), labels, paths


def extract_handcrafted_features(paths, return_stats=False):
    features = []
    stats_list = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        arr = np.asarray(image, dtype=np.float32) / 255.0
        height, width = arr.shape[:2]
        flat = arr.reshape(-1, 3)
        mean_rgb = flat.mean(axis=0)
        std_rgb = flat.std(axis=0)
        green_mask = (
            (flat[:, 1] > 0.24)
            & (flat[:, 1] > flat[:, 0] * 1.1)
            & (flat[:, 1] > flat[:, 2] * 1.1)
        )
        bright_mask = flat.mean(axis=1) > 0.7
        dark_mask = flat.mean(axis=1) < 0.2
        hist_r, _ = np.histogram(flat[:, 0], bins=8, range=(0.0, 1.0), density=True)
        hist_g, _ = np.histogram(flat[:, 1], bins=8, range=(0.0, 1.0), density=True)
        hist_b, _ = np.histogram(flat[:, 2], bins=8, range=(0.0, 1.0), density=True)
        handcrafted = np.concatenate(
            [
                np.array(
                    [
                        width / 512.0,
                        height / 512.0,
                        width / max(height, 1),
                        height / max(width, 1),
                        green_mask.mean(),
                        bright_mask.mean(),
                        dark_mask.mean(),
                    ],
                    dtype=np.float32,
                ),
                mean_rgb.astype(np.float32),
                std_rgb.astype(np.float32),
                hist_r.astype(np.float32),
                hist_g.astype(np.float32),
                hist_b.astype(np.float32),
            ]
        )
        features.append(handcrafted)
        stats_list.append(
            {
                "green_ratio": float(green_mask.mean()),
                "bright_ratio": float(bright_mask.mean()),
                "dark_ratio": float(dark_mask.mean()),
                "aspect": float(width / max(height, 1)),
            }
        )
    features = np.stack(features, axis=0)
    if return_stats:
        return features, stats_list
    return features


def apply_post_rules(paths, predictions, class_names):
    if not len(paths):
        return predictions

    _, stats_list = extract_handcrafted_features(paths, return_stats=True)
    updated = predictions.copy()
    class_to_id = {name: idx for idx, name in enumerate(class_names)}

    for index, (path, stats) in enumerate(zip(paths, stats_list)):
        predicted_name = class_names[int(updated[index])]

        # White background + thin bent board images are easily confused with crimp parts.
        if (
            predicted_name == "压接件"
            and stats["bright_ratio"] > 0.5
            and stats["green_ratio"] < 0.02
            and 0.8 < stats["aspect"] < 1.3
        ):
            updated[index] = class_to_id["板材外观"]
            continue

        # Large green PCB with dominant annular holes is more consistent with structure mounting holes.
        if (
            predicted_name in {"SMD", "THD", "板材外观"}
            and stats["green_ratio"] > 0.35
            and stats["bright_ratio"] < 0.2
            and stats["aspect"] > 1.8
        ):
            updated[index] = class_to_id["结构件"]

    return updated


def fit_classifier(classifier_name, train_features, train_labels):
    if classifier_name == "logreg":
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=5000, C=2.0, solver="lbfgs")),
            ]
        )
    elif classifier_name == "rbf-svm":
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(C=8.0, kernel="rbf", gamma="scale", probability=True)),
            ]
        )
    elif classifier_name == "knn1":
        model = Pipeline(
            [
                ("norm", Normalizer(norm="l2")),
                ("clf", KNeighborsClassifier(n_neighbors=1, metric="cosine")),
            ]
        )
    elif classifier_name == "knn3":
        model = Pipeline(
            [
                ("norm", Normalizer(norm="l2")),
                ("clf", KNeighborsClassifier(n_neighbors=3, metric="cosine")),
            ]
        )
    elif classifier_name == "prototype":
        normalized = train_features / np.linalg.norm(train_features, axis=1, keepdims=True).clip(min=1e-12)
        centroids = []
        for class_id in sorted(np.unique(train_labels)):
            class_features = normalized[train_labels == class_id]
            centroid = class_features.mean(axis=0)
            centroid /= np.linalg.norm(centroid).clip(min=1e-12)
            centroids.append(centroid)
        return {"type": "prototype", "centroids": np.stack(centroids, axis=0)}
    else:
        raise ValueError(f"Unsupported classifier: {classifier_name}")

    model.fit(train_features, train_labels)
    return model


def predict_classifier(model, classifier_name, features):
    if classifier_name == "prototype":
        normalized = features / np.linalg.norm(features, axis=1, keepdims=True).clip(min=1e-12)
        scores = normalized @ model["centroids"].T
        predictions = scores.argmax(axis=1)
        return predictions, scores

    predictions = model.predict(features)
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(features)
    else:
        decision = model.decision_function(features)
        if decision.ndim == 1:
            decision = np.stack([-decision, decision], axis=1)
        scores = decision
    return predictions, scores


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

    for arch in args.feature_archs:
        if arch not in MODEL_CONFIGS:
            raise ValueError(f"Unsupported feature arch: {arch}")

    samples, class_counts = collect_samples(data_root, args.class_names)
    train_samples, val_samples = stratified_split(samples, len(args.class_names), args.val_ratio, args.seed)
    transform = build_eval_transform(args.image_size)

    train_dataset = ImageClassificationDataset(train_samples, transform)
    val_dataset = ImageClassificationDataset(val_samples, transform)
    train_features, train_labels, train_paths = build_embedding_matrix(
        args.feature_archs,
        train_dataset,
        args.batch_size,
        args.num_workers,
        device,
        args.tta,
    )
    val_features, val_labels, val_paths = build_embedding_matrix(
        args.feature_archs,
        val_dataset,
        args.batch_size,
        args.num_workers,
        device,
        args.tta,
    )

    if args.add_handcrafted:
        train_features = np.concatenate([train_features, extract_handcrafted_features(train_paths)], axis=1)
        val_features = np.concatenate([val_features, extract_handcrafted_features(val_paths)], axis=1)

    model = fit_classifier(args.classifier, train_features, train_labels)
    train_predictions, _ = predict_classifier(model, args.classifier, train_features)
    val_predictions, val_scores = predict_classifier(model, args.classifier, val_features)
    use_post_rules = not args.disable_post_rules
    if use_post_rules:
        train_predictions = apply_post_rules(train_paths, train_predictions, args.class_names)
        val_predictions = apply_post_rules(val_paths, val_predictions, args.class_names)

    train_accuracy = accuracy_score(train_labels, train_predictions)
    val_accuracy = accuracy_score(val_labels, val_predictions)

    payload = {
        "type": "feature_classifier",
        "feature_archs": args.feature_archs,
        "classifier": args.classifier,
        "class_names": list(args.class_names),
        "class_counts": class_counts,
        "image_size": args.image_size,
        "tta": args.tta,
        "add_handcrafted": args.add_handcrafted,
        "apply_post_rules": use_post_rules,
        "train_size": len(train_samples),
        "val_size": len(val_samples),
        "train_accuracy": train_accuracy,
        "val_accuracy": val_accuracy,
        "val_misclassified": [
            {
                "path": path,
                "true_label": args.class_names[int(label)],
                "predicted_label": args.class_names[int(prediction)],
            }
            for path, label, prediction in zip(val_paths, val_labels, val_predictions)
            if label != prediction
        ],
    }

    save_json(output_dir / "metrics.json", payload)
    joblib.dump(
        {
            "model": model,
            "classifier": args.classifier,
            "feature_archs": args.feature_archs,
            "class_names": list(args.class_names),
            "image_size": args.image_size,
            "tta": args.tta,
            "add_handcrafted": args.add_handcrafted,
            "apply_post_rules": use_post_rules,
        },
        output_dir / "model.joblib",
    )
    save_json(
        output_dir / "split.json",
        {
            "train": [{"path": str(path), "label": args.class_names[label]} for path, label in train_samples],
            "val": [{"path": str(path), "label": args.class_names[label]} for path, label in val_samples],
        },
    )

    print(f"Device: {device}")
    print(f"Feature archs: {args.feature_archs}")
    print(f"Classifier: {args.classifier}")
    print(f"Train accuracy: {train_accuracy:.4f}")
    print(f"Val accuracy: {val_accuracy:.4f}")
    print(f"Saved model to {output_dir / 'model.joblib'}")


def predict(args):
    payload = joblib.load(args.model_path.resolve())
    device = resolve_device(args.device)
    transform = build_eval_transform(payload["image_size"])
    input_path = args.input.resolve()

    if input_path.is_dir():
        image_paths = list_images(input_path)
    else:
        image_paths = [input_path]

    dataset = PredictionDataset(image_paths, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    feature_blocks = []
    for arch in payload["feature_archs"]:
        model = build_feature_extractor(arch).to(device)
        block_features = []
        with torch.no_grad():
            for images, _paths in loader:
                images = images.to(device)
                if payload["tta"] == "flips":
                    variants = [
                        images,
                        torch.flip(images, dims=[3]),
                        torch.flip(images, dims=[2]),
                        torch.flip(images, dims=[2, 3]),
                    ]
                    features = [model(variant) for variant in variants]
                    features = torch.stack(features, dim=0).mean(dim=0)
                else:
                    features = model(images)
                if features.ndim > 2:
                    features = features.flatten(1)
                block_features.append(features.cpu().numpy())
        feature_blocks.append(np.concatenate(block_features, axis=0))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    features = np.concatenate(feature_blocks, axis=1)
    if payload.get("add_handcrafted"):
        features = np.concatenate([features, extract_handcrafted_features(image_paths)], axis=1)
    predictions, scores = predict_classifier(payload["model"], payload["classifier"], features)
    if payload.get("apply_post_rules", True):
        predictions = apply_post_rules(image_paths, predictions, payload["class_names"])

    results = []
    for path, prediction, score_vector in zip(image_paths, predictions, scores):
        score_vector = np.asarray(score_vector)
        confidence = float(np.max(score_vector))
        result = {
            "path": str(path),
            "predicted_label": payload["class_names"][int(prediction)],
            "confidence": confidence,
        }
        results.append(result)
        print(f"{path} -> {result['predicted_label']} ({confidence:.4f})")

    if args.output_json is not None:
        save_json(args.output_json.resolve(), results)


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
