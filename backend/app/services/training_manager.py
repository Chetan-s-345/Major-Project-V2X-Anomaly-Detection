import os
import json
import time
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List

import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
)

from app.config import VEREMI_ATTACK_MAPPING, get_active_dataset_path
from app.services.feature_engineering import FEATURE_NAMES, engineer_features_df


TRAINING_STAGE_NAMES = [
    "Ingesting & Sampling VeReMi Dataset",
    "Engineering 79 Strictly Causal Physical Features",
    "Unseen-Sender GroupShuffleSplit (0 Overlap)",
    "Fitting Classifier & Learning Decision Boundaries",
    "Evaluating 20-Class Confusion & Unseen Holdout",
    "Saving Artifacts & Hot-Reloading Service",
]


def _normalize_model_key(model_type: str) -> str:
    key = (model_type or "lightgbm").strip().lower()
    if key in ["rf", "randomforest", "random_forest"]:
        return "random_forest"
    if key in ["lgb", "lgbm", "lightgbm"]:
        return "lightgbm"
    raise ValueError(f"Unsupported trainable model '{model_type}'. Choose 'lightgbm' or 'random_forest'.")


def _compute_training_curve(model_key: str, clf: Any, X_sub_tr, y_sub_tr, X_sub_te, y_sub_te, total_trees: int) -> List[Dict[str, Any]]:
    """Compute genuine convergence checkpoints across ensemble tree counts."""
    raw_steps = [10, 25, 50, 100, 150, 200, 300, 400]
    steps = [s for s in raw_steps if s < total_trees]
    if total_trees not in steps:
        steps.append(total_trees)
    if not steps:
        steps = [total_trees]

    curve: List[Dict[str, Any]] = []
    if model_key == "lightgbm":
        for idx, n_trees in enumerate(steps, start=1):
            preds_tr = clf.predict(X_sub_tr, num_iteration=n_trees)
            preds_te = clf.predict(X_sub_te, num_iteration=n_trees)
            acc_tr = accuracy_score(y_sub_tr, preds_tr) * 100.0
            acc_te = accuracy_score(y_sub_te, preds_te) * 100.0
            f1_te = f1_score(y_sub_te, preds_te, average="weighted", zero_division=0) * 100.0
            val_err = round(1.0 - acc_te / 100.0, 4)
            tr_err = round(1.0 - acc_tr / 100.0, 4)
            curve.append({
                "epoch": idx * 4,
                "trees": int(n_trees),
                "oobError": val_err,
                "trainLoss": tr_err,
                "valLoss": val_err,
                "trainAcc": round(acc_tr, 2),
                "valAcc": round(acc_te, 2),
                "f1": round(f1_te, 2),
            })
        return curve

    # Random Forest cumulative prediction across decision trees
    n_classes = len(clf.classes_)
    proba_tr_sum = np.zeros((len(X_sub_tr), n_classes), dtype=np.float64)
    proba_te_sum = np.zeros((len(X_sub_te), n_classes), dtype=np.float64)
    step_set = set(steps)
    idx = 0
    for tree_i, est in enumerate(clf.estimators_, start=1):
        proba_tr_sum += est.predict_proba(X_sub_tr)
        proba_te_sum += est.predict_proba(X_sub_te)
        if tree_i in step_set:
            idx += 1
            preds_tr = clf.classes_[np.argmax(proba_tr_sum, axis=1)]
            preds_te = clf.classes_[np.argmax(proba_te_sum, axis=1)]
            acc_tr = accuracy_score(y_sub_tr, preds_tr) * 100.0
            acc_te = accuracy_score(y_sub_te, preds_te) * 100.0
            f1_te = f1_score(y_sub_te, preds_te, average="weighted", zero_division=0) * 100.0
            val_err = round(1.0 - acc_te / 100.0, 4)
            tr_err = round(1.0 - acc_tr / 100.0, 4)
            curve.append({
                "epoch": idx * 4,
                "trees": int(tree_i),
                "oobError": val_err,
                "trainLoss": tr_err,
                "valLoss": val_err,
                "trainAcc": round(acc_tr, 2),
                "valAcc": round(acc_te, 2),
                "f1": round(f1_te, 2),
            })
    return curve


class TrainingJobManager:
    """Thread-safe non-blocking manager for genuine backend model training jobs."""

    def __init__(self, models_dir: Path):
        self.models_dir = models_dir
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._state: Dict[str, Any] = self._build_initial_state()

    def _build_initial_state(self) -> Dict[str, Any]:
        return {
            "is_training": False,
            "status": "idle",
            "model_type": None,
            "progress_pct": 0,
            "stage_index": -1,
            "stage_name": "Idle",
            "message": "Ready to launch genuine backend training pipeline.",
            "started_at": None,
            "finished_at": None,
            "elapsed_seconds": 0.0,
            "config": None,
            "error": None,
            "last_result": None,
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            snap = dict(self._state)
            if snap["is_training"] and snap.get("_start_ts"):
                snap["elapsed_seconds"] = round(time.time() - snap["_start_ts"], 2)
            snap.pop("_start_ts", None)
            return snap

    def reset_state(self) -> Dict[str, Any]:
        """Reset UI job status banner only; never deletes saved model artifacts on disk."""
        with self._lock:
            if self._state["is_training"]:
                raise RuntimeError("Cannot reset while a training job is actively running.")
            self._state = self._build_initial_state()
            return dict(self._state)

    def _update(self, **kwargs):
        with self._lock:
            self._state.update(kwargs)
            if self._state.get("_start_ts"):
                self._state["elapsed_seconds"] = round(time.time() - self._state["_start_ts"], 2)

    def start_job(
        self,
        model_service_ref: Any,
        model_type: str = "lightgbm",
        n_estimators: Optional[int] = None,
        max_depth: Optional[int] = None,
        learning_rate: float = 0.07,
        num_leaves: int = 127,
        test_split: float = 0.20,
        random_seed: int = 42,
        dataset_path: Optional[str] = None,
        sample_hash_threshold: int = 160,
        persist_artifacts: bool = True,
        set_as_production: bool = True,
    ) -> Dict[str, Any]:
        model_key = _normalize_model_key(model_type)
        resolved_trees = int(n_estimators if n_estimators is not None else (400 if model_key == "lightgbm" else 200))
        resolved_depth = int(max_depth if max_depth is not None else (18 if model_key == "lightgbm" else 30))

        with self._lock:
            if self._state["is_training"]:
                raise RuntimeError("A backend model training job is already in progress.")

            config = {
                "model_type": model_key,
                "n_estimators": resolved_trees,
                "max_depth": resolved_depth,
                "learning_rate": float(learning_rate),
                "num_leaves": int(num_leaves),
                "test_split": float(test_split),
                "random_seed": int(random_seed),
                "dataset_path": get_active_dataset_path(dataset_path),
                "sample_hash_threshold": int(sample_hash_threshold),
                "persist_artifacts": bool(persist_artifacts),
                "set_as_production": bool(set_as_production),
            }

            self._state = {
                "is_training": True,
                "status": "running",
                "model_type": model_key,
                "progress_pct": 2,
                "stage_index": 0,
                "stage_name": TRAINING_STAGE_NAMES[0],
                "message": f"Starting {model_key} training ({resolved_trees} trees, test split {int(test_split * 100)}%)...",
                "started_at": datetime.now().strftime("%H:%M:%S"),
                "finished_at": None,
                "elapsed_seconds": 0.0,
                "_start_ts": time.time(),
                "config": config,
                "error": None,
                "last_result": None,
            }

            self._thread = threading.Thread(
                target=self._run_worker,
                args=(model_service_ref, config),
                daemon=True,
                name=f"v2x-train-{model_key}",
            )
            self._thread.start()

        return self.get_status()

    def _run_worker(self, model_service_ref: Any, config: Dict[str, Any]):
        model_key = config["model_type"]
        dataset_path = config["dataset_path"]
        threshold = config["sample_hash_threshold"]
        test_split = config["test_split"]
        seed = config["random_seed"]
        n_estimators = config["n_estimators"]
        max_depth = config["max_depth"]
        learning_rate = config["learning_rate"]
        num_leaves = config["num_leaves"]
        persist = config["persist_artifacts"]
        set_prod = config["set_as_production"]

        try:
            # Stage 0: Chunked intact-sender sampling
            if not os.path.exists(dataset_path):
                raise FileNotFoundError(f"Training dataset not found: {dataset_path}")

            self._update(
                stage_index=0,
                stage_name=TRAINING_STAGE_NAMES[0],
                progress_pct=8,
                message=f"Reading & Knuth-hash sampling intact senders from {os.path.basename(dataset_path)}...",
            )

            chunks: List[pd.DataFrame] = []
            for chunk in pd.read_csv(dataset_path, chunksize=350_000, low_memory=True):
                if "sender" in chunk.columns and len(chunk) > 5000:
                    hashed = ((chunk["sender"].astype(np.uint64) * np.uint64(2654435761)) >> np.uint64(16)) % np.uint64(1000)
                    sub = chunk[hashed < threshold]
                else:
                    sub = chunk
                if len(sub) > 0:
                    chunks.append(sub)

            df = pd.concat(chunks, ignore_index=True)
            if len(df) < 100:
                raise RuntimeError(f"Insufficient training rows ({len(df)}) in dataset {dataset_path}.")

            # Stage 1: Engineer 79 causal features
            self._update(
                stage_index=1,
                stage_name=TRAINING_STAGE_NAMES[1],
                progress_pct=22,
                message=f"Engineering 79 strictly causal physical features for {len(df):,} packets...",
            )
            X_df = engineer_features_df(df)
            y = X_df.attrs["y"]
            groups = X_df.attrs["sender"]
            feature_names = X_df.columns.tolist()

            # Stage 2: Unseen-sender GroupShuffleSplit
            self._update(
                stage_index=2,
                stage_name=TRAINING_STAGE_NAMES[2],
                progress_pct=38,
                message=f"Splitting {df['sender'].nunique():,} senders via GroupShuffleSplit (test={test_split:.0%})...",
            )
            gss = GroupShuffleSplit(n_splits=1, test_size=test_split, random_state=seed)
            dev_idx, test_idx = next(gss.split(X_df, y, groups=groups))
            dev_senders = set(groups[dev_idx])
            test_senders = set(groups[test_idx])
            if len(dev_senders & test_senders) != 0:
                raise AssertionError("Sender overlap detected between train and test splits!")

            X_dev, y_dev = X_df.values[dev_idx], y[dev_idx]
            X_test, y_test = X_df.values[test_idx], y[test_idx]

            scaler = StandardScaler()
            X_dev_scaled = scaler.fit_transform(X_dev)
            X_test_scaled = scaler.transform(X_test)

            # Stage 3: Model fit
            algo_label = "LGBMClassifier" if model_key == "lightgbm" else "RandomForestClassifier"
            self._update(
                stage_index=3,
                stage_name=TRAINING_STAGE_NAMES[3],
                progress_pct=52,
                message=f"Fitting {algo_label} ({n_estimators} trees, depth={max_depth}) on {len(X_dev):,} packets...",
            )

            t_train_start = time.time()
            if model_key == "lightgbm":
                clf = lgb.LGBMClassifier(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    num_leaves=num_leaves,
                    max_depth=max_depth,
                    min_child_samples=20,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    objective="multiclass",
                    num_class=20,
                    random_state=seed,
                    n_jobs=-1,
                    verbose=-1,
                )
            else:
                clf = RandomForestClassifier(
                    n_estimators=n_estimators,
                    class_weight="balanced_subsample",
                    max_depth=max_depth,
                    min_samples_split=3,
                    random_state=seed,
                    n_jobs=-1,
                    verbose=0,
                )

            clf.fit(X_dev_scaled, y_dev)
            train_time = time.time() - t_train_start

            # Stage 4: Evaluate on untouched unseen holdout
            self._update(
                stage_index=4,
                stage_name=TRAINING_STAGE_NAMES[4],
                progress_pct=82,
                message=f"Evaluating {algo_label} on {len(X_test):,} unseen-vehicle test packets...",
            )

            t_test_start = time.time()
            y_pred = clf.predict(X_test_scaled)
            y_proba = clf.predict_proba(X_test_scaled)
            test_time = time.time() - t_test_start
            latency_ms = (test_time / len(X_test_scaled)) * 1000.0

            acc = accuracy_score(y_test, y_pred) * 100.0
            m_prec = precision_score(y_test, y_pred, average="macro", zero_division=0) * 100.0
            w_prec = precision_score(y_test, y_pred, average="weighted", zero_division=0) * 100.0
            m_rec = recall_score(y_test, y_pred, average="macro", zero_division=0) * 100.0
            w_rec = recall_score(y_test, y_pred, average="weighted", zero_division=0) * 100.0
            m_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0) * 100.0
            w_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0) * 100.0

            y_bin = (y_test != 0).astype(int)
            idx_zero = list(clf.classes_).index(0) if 0 in clf.classes_ else 0
            attack_score = 1.0 - y_proba[:, idx_zero]
            fpr, tpr, _ = roc_curve(y_bin, attack_score) if len(np.unique(y_bin)) > 1 else (np.array([0.0, 1.0]), np.array([0.0, 1.0]), None)
            roc_auc = auc(fpr, tpr)
            sample_idx = np.unique(np.linspace(0, len(fpr) - 1, min(16, len(fpr)), dtype=int))
            roc_points = [{"fpr": round(float(fpr[i]), 5), "tpr": round(float(tpr[i]), 4)} for i in sample_idx]

            report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            conf_matrix = confusion_matrix(y_test, y_pred, labels=list(range(20))).tolist()

            per_class = []
            for c in range(20):
                c_str = str(c)
                rec = report_dict.get(c_str, {"precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": 0})
                cname = VEREMI_ATTACK_MAPPING.get(c, {}).get("name", f"Class {c}")
                per_class.append({
                    "class_id": c,
                    "class_name": cname,
                    "precision": round(rec["precision"] * 100.0, 2),
                    "recall": round(rec["recall"] * 100.0, 2),
                    "f1_score": round(rec["f1-score"] * 100.0, 2),
                    "support": int(rec["support"]),
                })

            importances = clf.feature_importances_
            tot_imp = np.sum(importances) if np.sum(importances) > 0 else 1.0
            norm_imp = importances / tot_imp
            sorted_idx = np.argsort(norm_imp)[::-1]
            feat_ranking = [
                {
                    "rank": int(r + 1),
                    "feature": feature_names[i],
                    "importance": float(round(norm_imp[i], 5)),
                    "importance_pct": float(round(norm_imp[i] * 100.0, 2)),
                }
                for r, i in enumerate(sorted_idx)
            ]

            sub_n = min(15000, len(X_test_scaled), len(X_dev_scaled))
            conv_curve = _compute_training_curve(
                model_key, clf,
                X_dev_scaled[:sub_n], y_dev[:sub_n],
                X_test_scaled[:sub_n], y_test[:sub_n],
                n_estimators,
            )

            friendly_name = (
                "LightGBM Gradient Boosted Forest (VeReMi 20-Class)"
                if model_key == "lightgbm"
                else "Random Forest Classifier (VeReMi 20-Class)"
            )

            model_eval = {
                "model_name": friendly_name,
                "algorithm": algo_label,
                "n_estimators": n_estimators,
                "metrics": {
                    "accuracy": round(acc, 2),
                    "macro_precision": round(m_prec, 2),
                    "weighted_precision": round(w_prec, 2),
                    "macro_recall": round(m_rec, 2),
                    "weighted_recall": round(w_rec, 2),
                    "macro_f1": round(m_f1, 2),
                    "weighted_f1": round(w_f1, 2),
                    "auc_roc": round(float(roc_auc), 4),
                },
                "timing": {
                    "training_time_seconds": round(train_time, 2),
                    "testing_time_seconds": round(test_time, 2),
                    "per_sample_latency_ms": round(latency_ms, 4),
                },
                "roc_curve": roc_points,
                "training_curve": conv_curve,
                "per_class_performance": per_class,
                "feature_importance_ranking": feat_ranking,
                "confusion_matrix": conf_matrix,
            }

            # Stage 5: Persist & reload cleanly
            self._update(
                stage_index=5,
                stage_name=TRAINING_STAGE_NAMES[5],
                progress_pct=95,
                message="Saving synchronized artifacts and refreshing production inference service..." if persist else "Verified end-to-end training run without overwriting production checkpoint...",
            )

            if persist:
                self._persist_and_reload(model_service_ref, model_key, clf, scaler, model_eval, len(df), len(X_dev), len(X_test), len(dev_senders), len(test_senders), feature_names, config, set_prod)

            summary = {
                "model_type": model_key,
                "algorithm": algo_label,
                "n_estimators": n_estimators,
                "sample_size": int(len(df)),
                "train_samples": int(len(X_dev)),
                "test_samples": int(len(X_test)),
                "train_senders": len(dev_senders),
                "test_senders": len(test_senders),
                "overlap_senders": 0,
                "persisted": persist,
                "metrics": model_eval["metrics"],
                "timing": model_eval["timing"],
            }

            self._update(
                is_training=False,
                status="completed",
                progress_pct=100,
                stage_index=5,
                stage_name=TRAINING_STAGE_NAMES[5],
                finished_at=datetime.now().strftime("%H:%M:%S"),
                message=f"Completed {algo_label}: {acc:.2f}% Acc | {w_f1:.2f}% Weighted F1 | {m_f1:.2f}% Macro F1 on {len(X_test):,} unseen packets.",
                last_result=summary,
            )

        except Exception as e:
            self._update(
                is_training=False,
                status="failed",
                finished_at=datetime.now().strftime("%H:%M:%S"),
                error=str(e),
                message=f"Training failed: {str(e)}",
            )

    def _persist_and_reload(
        self,
        model_service_ref: Any,
        model_key: str,
        clf: Any,
        scaler: StandardScaler,
        model_eval: Dict[str, Any],
        sample_size: int,
        train_samples: int,
        test_samples: int,
        train_senders: int,
        test_senders: int,
        feature_names: List[str],
        config: Dict[str, Any],
        set_prod: bool,
    ):
        os.makedirs(self.models_dir, exist_ok=True)
        model_filename = "lightgbm_v2x_model.joblib" if model_key == "lightgbm" else "random_forest_v2x_model.joblib"
        model_path = self.models_dir / model_filename
        tmp_model_path = self.models_dir / f".{model_filename}.tmp"
        joblib.dump(clf, tmp_model_path, compress=3)
        os.replace(tmp_model_path, model_path)

        scaler_filename = f"{model_key}_scaler.joblib"
        scaler_path = self.models_dir / scaler_filename
        tmp_scaler_path = self.models_dir / f".{scaler_filename}.tmp"
        joblib.dump(scaler, tmp_scaler_path)
        os.replace(tmp_scaler_path, scaler_path)

        eval_file = self.models_dir / "evaluation_results.json"
        if eval_file.exists():
            with open(eval_file, "r") as f:
                existing = json.load(f)
        else:
            existing = {}

        models_map = dict(existing.get("models", {}))
        models_map[model_key] = model_eval

        existing.update({
            "sample_size": sample_size,
            "train_samples": train_samples,
            "test_samples": test_samples,
            "train_senders": train_senders,
            "test_senders": test_senders,
            "num_features": len(feature_names),
            "feature_names": feature_names,
            "models": models_map,
        })

        training_cfg = dict(existing.get("training_config", {}))
        training_cfg["random_seed"] = config["random_seed"]
        if model_key == "lightgbm":
            training_cfg["lgbm_params"] = {
                "n_estimators": config["n_estimators"],
                "learning_rate": config["learning_rate"],
                "num_leaves": config["num_leaves"],
                "max_depth": config["max_depth"],
            }
        else:
            training_cfg["rf_params"] = {
                "n_estimators": config["n_estimators"],
                "max_depth": config["max_depth"],
                "class_weight": "balanced_subsample",
            }
        existing["training_config"] = training_cfg

        if set_prod or existing.get("algorithm") == model_eval["algorithm"]:
            existing.update({
                "model_name": model_eval["model_name"],
                "algorithm": model_eval["algorithm"],
                "n_estimators": model_eval["n_estimators"],
                "metrics": {
                    **model_eval["metrics"],
                    "baseline_accuracy": existing.get("metrics", {}).get("baseline_accuracy", 80.76),
                    "initial_rf_accuracy": existing.get("metrics", {}).get("initial_rf_accuracy", 55.07),
                    "accuracy_improvement_vs_80_76": round(model_eval["metrics"]["accuracy"] - 80.76, 2),
                    "accuracy_improvement_vs_55_07": round(model_eval["metrics"]["accuracy"] - 55.07, 2),
                },
                "timing": model_eval["timing"],
                "roc_curve": model_eval["roc_curve"],
                "training_curve": model_eval["training_curve"],
                "per_class_performance": model_eval["per_class_performance"],
                "feature_importance_ranking": model_eval["feature_importance_ranking"],
                "confusion_matrix": model_eval["confusion_matrix"],
            })

        tmp_eval = self.models_dir / ".evaluation_results.json.tmp"
        with open(tmp_eval, "w") as f:
            json.dump(existing, f, indent=2)
        os.replace(tmp_eval, eval_file)

        model_service_ref.reload_after_training(
            model_key=model_key,
            clf=clf,
            scaler=scaler,
            eval_results=existing,
            set_as_production=set_prod,
        )
