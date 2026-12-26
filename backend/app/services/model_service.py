import os
import json
import time
import threading
from collections import deque, OrderedDict
from pathlib import Path
from typing import Dict, List, Any, Optional, Deque
import numpy as np
import joblib

from app.config import VEREMI_ATTACK_MAPPING
from app.services.feature_engineering import extract_features_from_dict, FEATURE_NAMES
from app.services.training_manager import TrainingJobManager

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"
LGBM_MODEL_FILE = MODELS_DIR / "lightgbm_v2x_model.joblib"
RF_MODEL_FILE = MODELS_DIR / "random_forest_v2x_model.joblib"
SCALER_FILE = MODELS_DIR / "scaler.joblib"
LGBM_SCALER_FILE = MODELS_DIR / "lightgbm_scaler.joblib"
RF_SCALER_FILE = MODELS_DIR / "random_forest_scaler.joblib"
CLASS_MAP_FILE = MODELS_DIR / "class_mapping.json"
FEATURE_NAMES_FILE = MODELS_DIR / "feature_names.json"
EVAL_RESULTS_FILE = MODELS_DIR / "evaluation_results.json"


class ModelService:
    """
    Singleton service managing BOTH trained LightGBM and Random Forest classifiers
    for V2X BSM misbehavior detection. Pre-loads models, scaler, class maps, and
    evaluation metrics at startup, and maintains bounded per-vehicle kinematic history
    for causal trajectory inference.
    """
    _instance: Optional["ModelService"] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelService, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return

        self.models: Dict[str, Any] = {}
        self.scalers: Dict[str, Any] = {}
        self.default_model_key: str = "lightgbm"
        self.model = None
        self.scaler = None
        self.class_mapping: Dict[int, str] = {}
        self.feature_names: List[str] = list(FEATURE_NAMES)
        self.evaluation_results: Dict[str, Any] = {}
        self.is_loaded = False
        self.load_error: Optional[str] = None
        self.load_duration_seconds: float = 0.0
        self.training_manager = TrainingJobManager(MODELS_DIR)

        # Bounded per-vehicle kinematic state tracker (LRU capped at 2,000 vehicles)
        self._history_lock = threading.Lock()
        self._vehicle_history: "OrderedDict[str, Deque[Dict[str, float]]]" = OrderedDict()
        self._max_tracked_vehicles = 2000

        self.load_artifacts()
        self._initialized = True

    def load_artifacts(self) -> bool:
        """Load LightGBM, Random Forest, scaler, and evaluation metadata into memory."""
        start_time = time.time()
        try:
            if not SCALER_FILE.exists():
                raise FileNotFoundError(f"Fitted scaler not found at {SCALER_FILE}")
            if not CLASS_MAP_FILE.exists():
                raise FileNotFoundError(f"Class map not found at {CLASS_MAP_FILE}")
            if not FEATURE_NAMES_FILE.exists():
                raise FileNotFoundError(f"Feature names not found at {FEATURE_NAMES_FILE}")

            loaded_models: Dict[str, Any] = {}
            if LGBM_MODEL_FILE.exists():
                loaded_models["lightgbm"] = joblib.load(LGBM_MODEL_FILE)
            if RF_MODEL_FILE.exists():
                loaded_models["random_forest"] = joblib.load(RF_MODEL_FILE)

            if not loaded_models:
                raise FileNotFoundError(
                    f"No trained model files found in {MODELS_DIR} "
                    f"(expected {LGBM_MODEL_FILE.name} or {RF_MODEL_FILE.name})"
                )

            self.models = loaded_models
            self.scaler = joblib.load(SCALER_FILE)
            self.scalers = {
                "lightgbm": joblib.load(LGBM_SCALER_FILE) if LGBM_SCALER_FILE.exists() else self.scaler,
                "random_forest": joblib.load(RF_SCALER_FILE) if RF_SCALER_FILE.exists() else self.scaler,
            }

            with open(CLASS_MAP_FILE, "r") as f:
                raw_map = json.load(f)
                self.class_mapping = {int(k): v for k, v in raw_map.items()}

            with open(FEATURE_NAMES_FILE, "r") as f:
                self.feature_names = json.load(f)

            if EVAL_RESULTS_FILE.exists():
                with open(EVAL_RESULTS_FILE, "r") as f:
                    self.evaluation_results = json.load(f)
            else:
                self.evaluation_results = {}

            preferred = self.evaluation_results.get("deployed_model")
            if preferred in loaded_models:
                self.default_model_key = preferred
            else:
                self.default_model_key = "lightgbm" if "lightgbm" in loaded_models else "random_forest"
            self.model = loaded_models[self.default_model_key]

            self.is_loaded = True
            self.load_error = None
            self.load_duration_seconds = round(time.time() - start_time, 3)
            print(
                f"[ModelService] Loaded models {list(self.models.keys())} "
                f"successfully ({self.load_duration_seconds}s)"
            )
            return True

        except Exception as e:
            self.is_loaded = False
            self.load_error = str(e)
            self.load_duration_seconds = round(time.time() - start_time, 3)
            print(f"[ModelService] Failed to load model artifacts: {e}")
            return False

    def _resolve_model(self, model_type: Optional[str] = None):
        raw = model_type if isinstance(model_type, str) else None
        key = (raw or self.default_model_key).strip().lower()
        if key in ["rf", "randomforest", "random_forest"]:
            key = "random_forest"
        elif key in ["lgb", "lgbm", "lightgbm"]:
            key = "lightgbm"

        if key in self.models:
            return key, self.models[key]
        return self.default_model_key, self.models[self.default_model_key]

    def _get_vehicle_history(self, vehicle_key: str) -> Deque[Dict[str, float]]:
        with self._history_lock:
            if vehicle_key in self._vehicle_history:
                self._vehicle_history.move_to_end(vehicle_key)
                return self._vehicle_history[vehicle_key]
            dq: Deque[Dict[str, float]] = deque(maxlen=5)
            self._vehicle_history[vehicle_key] = dq
            if len(self._vehicle_history) > self._max_tracked_vehicles:
                self._vehicle_history.popitem(last=False)
            return dq

    def _resolve_scaler(self, model_key: str):
        return self.scalers.get(model_key) or self.scaler

    def set_active_model(self, model_type: str) -> Dict[str, Any]:
        """Switch the live production inference model ('lightgbm' or 'random_forest')."""
        if not self.is_loaded:
            if not self.load_artifacts():
                raise RuntimeError("Models are not loaded: " + str(self.load_error))

        key = (model_type or "").strip().lower()
        if key in ["rf", "randomforest", "random_forest"]:
            key = "random_forest"
        elif key in ["lgb", "lgbm", "lightgbm"]:
            key = "lightgbm"
        else:
            raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'lightgbm' or 'random_forest'.")

        if key not in self.models:
            raise FileNotFoundError(f"Model '{key}' is not currently loaded on disk.")

        self.default_model_key = key
        self.model = self.models[key]

        # Keep evaluation_results top-level deployed_model synchronized
        if isinstance(self.evaluation_results, dict):
            self.evaluation_results["deployed_model"] = key
            model_specific = self.evaluation_results.get("models", {}).get(key)
            if model_specific:
                self.evaluation_results.update({
                    "model_name": model_specific["model_name"],
                    "algorithm": model_specific["algorithm"],
                    "n_estimators": model_specific["n_estimators"],
                    "timing": model_specific["timing"],
                    "per_class_performance": model_specific["per_class_performance"],
                    "feature_importance_ranking": model_specific["feature_importance_ranking"],
                    "confusion_matrix": model_specific["confusion_matrix"],
                })
                if "roc_curve" in model_specific:
                    self.evaluation_results["roc_curve"] = model_specific["roc_curve"]
                if "training_curve" in model_specific:
                    self.evaluation_results["training_curve"] = model_specific["training_curve"]
                if "metrics" in model_specific:
                    existing_m = self.evaluation_results.get("metrics", {})
                    self.evaluation_results["metrics"] = {
                        **existing_m,
                        **model_specific["metrics"],
                    }
            if EVAL_RESULTS_FILE.exists():
                tmp_eval = MODELS_DIR / ".evaluation_results.json.tmp"
                with open(tmp_eval, "w") as f:
                    json.dump(self.evaluation_results, f, indent=2)
                os.replace(tmp_eval, EVAL_RESULTS_FILE)

        return self.get_status()

    def start_training_job(self, **kwargs) -> Dict[str, Any]:
        return self.training_manager.start_job(self, **kwargs)

    def get_training_status(self) -> Dict[str, Any]:
        return self.training_manager.get_status()

    def reset_training_status(self) -> Dict[str, Any]:
        """Clear UI/job progress banner without deleting any saved model checkpoint files."""
        return self.training_manager.reset_state()

    def reload_after_training(
        self,
        model_key: str,
        clf: Any,
        scaler: Any,
        eval_results: Dict[str, Any],
        set_as_production: bool = True,
    ):
        self.models[model_key] = clf
        self.scalers[model_key] = scaler
        if set_as_production:
            self.default_model_key = model_key
            self.model = clf
            self.scaler = scaler
        eval_results["deployed_model"] = self.default_model_key
        self.evaluation_results = eval_results
        self.is_loaded = True
        self.load_error = None

    def get_status(self, model_type: Optional[str] = None) -> Dict[str, Any]:
        """Return live health and configuration metadata of loaded models."""
        if not self.is_loaded:
            return {
                "status": "unloaded",
                "error": self.load_error,
                "is_ready": False,
                "model_loaded": False,
            }

        active_key, active_model = self._resolve_model(model_type)
        algo_name = getattr(active_model, "__class__", type(active_model)).__name__
        n_estimators = getattr(active_model, "n_estimators", 200)
        n_classes = len(self.class_mapping)
        n_features = len(self.feature_names)

        model_eval = self.evaluation_results.get("models", {}).get(active_key)
        if model_eval:
            acc = model_eval["metrics"].get("accuracy", 0.0)
            wf1 = model_eval["metrics"].get("weighted_f1", 0.0)
            mf1 = model_eval["metrics"].get("macro_f1", 0.0)
            auc_roc = model_eval["metrics"].get("auc_roc", 0.0)
            model_name = model_eval.get("model_name", f"{algo_name} (VeReMi 20-Class)")
        else:
            acc = self.evaluation_results.get("metrics", {}).get("accuracy", 0.0)
            wf1 = self.evaluation_results.get("metrics", {}).get("weighted_f1", 0.0)
            mf1 = self.evaluation_results.get("metrics", {}).get("macro_f1", 0.0)
            auc_roc = self.evaluation_results.get("metrics", {}).get("auc_roc", 0.0)
            model_name = self.evaluation_results.get("model_name", f"{algo_name} (VeReMi 20-Class)")

        active_file = LGBM_MODEL_FILE if active_key == "lightgbm" else RF_MODEL_FILE
        file_mb = round(active_file.stat().st_size / (1024 * 1024), 2) if active_file.exists() else 0.0

        return {
            "status": "ready",
            "is_ready": True,
            "model_loaded": True,
            "active_model": active_key,
            "production_model": self.default_model_key,
            "models_loaded": {
                "lightgbm": "lightgbm" in self.models,
                "random_forest": "random_forest" in self.models,
            },
            "model_name": model_name,
            "algorithm": algo_name,
            "n_estimators": n_estimators,
            "trained_classes_count": n_classes,
            "features_count": n_features,
            "features": self.feature_names,
            "load_duration_seconds": self.load_duration_seconds,
            "model_file_size_mb": file_mb,
            "training_samples": self.evaluation_results.get("sample_size", 0),
            "overall_accuracy_pct": acc,
            "weighted_f1_pct": wf1,
            "macro_f1_pct": mf1,
            "auc_roc": auc_roc,
        }

    def get_metrics(self, model_type: Optional[str] = None) -> Dict[str, Any]:
        """Return actual test-set evaluation results for the active production or requested model."""
        if not self.evaluation_results and EVAL_RESULTS_FILE.exists():
            with open(EVAL_RESULTS_FILE, "r") as f:
                self.evaluation_results = json.load(f)

        base = dict(self.evaluation_results)
        requested_key, _ = self._resolve_model(model_type or self.default_model_key)
        model_specific = base.get("models", {}).get(requested_key)
        if model_specific:
            base.update({
                "model_name": model_specific["model_name"],
                "algorithm": model_specific["algorithm"],
                "n_estimators": model_specific["n_estimators"],
                "metrics": {
                    **model_specific["metrics"],
                    "baseline_accuracy": base.get("metrics", {}).get("baseline_accuracy", 80.76),
                    "accuracy_improvement": round(
                        model_specific["metrics"]["accuracy"] - base.get("metrics", {}).get("baseline_accuracy", 80.76),
                        2
                    ),
                },
                "timing": model_specific["timing"],
                "roc_curve": model_specific.get("roc_curve", base.get("roc_curve", [])),
                "training_curve": model_specific.get(
                    "training_curve",
                    base.get("training_curve", []) if requested_key == "lightgbm" else [],
                ),
                "per_class_performance": model_specific["per_class_performance"],
                "feature_importance_ranking": model_specific["feature_importance_ranking"],
                "confusion_matrix": model_specific["confusion_matrix"],
            })

        conf_matrix = base.get("confusion_matrix", [])
        binary_summary = {"true_negative": 0, "false_positive": 0, "false_negative": 0, "true_positive": 0}

        if conf_matrix and len(conf_matrix) == 20:
            tn = conf_matrix[0][0]
            fp = sum(conf_matrix[0][1:])
            fn = sum(conf_matrix[i][0] for i in range(1, 20))
            tp = sum(conf_matrix[i][j] for i in range(1, 20) for j in range(1, 20))
            tot = tp + tn + fp + fn
            binary_summary = {
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
                "binary_accuracy": round((tp + tn) / tot * 100, 2) if tot > 0 else 0.0,
                "binary_precision": round(tp / (tp + fp) * 100, 2) if (tp + fp) > 0 else 0.0,
                "binary_recall": round(tp / (tp + fn) * 100, 2) if (tp + fn) > 0 else 0.0,
                "binary_specificity": round(tn / (tn + fp) * 100, 2) if (tn + fp) > 0 else 0.0,
            }

        return {
            **base,
            "active_model": requested_key,
            "production_model": self.default_model_key,
            "binary_summary": binary_summary,
            "status": "ready" if self.is_loaded else "offline",
        }

    def _extract_features_for_packet(self, packet: Dict[str, Any], use_history: bool = True) -> List[float]:
        # Only track per-vehicle state if vehicle_id/senderPseudo is present and packet didn't opt out
        if use_history:
            veh_key = str(
                packet.get("senderPseudo")
                or packet.get("vehicle_id")
                or packet.get("sender_id")
                or ""
            ).strip()
            if veh_key and veh_key not in ["0xV2X-TEST", "0xV2X-NODE"]:
                hist = self._get_vehicle_history(veh_key)
                return extract_features_from_dict(packet, history=hist)
        return extract_features_from_dict(packet, history=None)

    def predict_single(self, packet: Dict[str, Any], model_type: Optional[str] = None) -> Dict[str, Any]:
        """Run inference on a single BSM packet using LightGBM or Random Forest."""
        if not self.is_loaded:
            if not self.load_artifacts():
                raise RuntimeError("Model is not loaded: " + str(self.load_error))

        req_model = model_type or packet.get("model_type")
        model_key, clf = self._resolve_model(req_model)

        t0 = time.perf_counter()
        use_hist = bool(packet.get("use_history", True))
        features = self._extract_features_for_packet(packet, use_history=use_hist)
        X_raw = np.nan_to_num(np.array([features], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        scaler = self._resolve_scaler(model_key)
        X_scaled = scaler.transform(X_raw)

        pred_class_id = int(clf.predict(X_scaled)[0])
        probabilities = clf.predict_proba(X_scaled)[0]
        t_elapsed_ms = (time.perf_counter() - t0) * 1000.0

        classes_arr = [int(c) for c in getattr(clf, "classes_", range(len(probabilities)))]
        pred_idx = classes_arr.index(pred_class_id) if pred_class_id in classes_arr else int(np.argmax(probabilities))
        pred_class_id = classes_arr[pred_idx]
        zero_idx = classes_arr.index(0) if 0 in classes_arr else 0

        tax_info = VEREMI_ATTACK_MAPPING.get(pred_class_id, {
            "name": self.class_mapping.get(pred_class_id, f"Attack Class {pred_class_id}"),
            "category": "Misbehavior" if pred_class_id != 0 else "Normal",
            "severity": "HIGH" if pred_class_id != 0 else "NONE"
        })
        class_name = self.class_mapping.get(pred_class_id) or tax_info.get("name", f"Attack Class {pred_class_id}")

        is_malicious = (pred_class_id != 0)
        verification_status = "MALICIOUS" if is_malicious else "VERIFIED"
        confidence = float(probabilities[pred_idx]) * 100.0
        anomaly_score = float(1.0 - probabilities[zero_idx]) if 0 in classes_arr else float(is_malicious)

        top_indices = np.argsort(probabilities)[::-1][:3]
        top_candidates = [
            {
                "class_id": int(classes_arr[idx]),
                "name": self.class_mapping.get(int(classes_arr[idx])) or VEREMI_ATTACK_MAPPING.get(int(classes_arr[idx]), {}).get("name", f"Class {classes_arr[idx]}"),
                "probability": round(float(probabilities[idx]) * 100.0, 2),
            }
            for idx in top_indices
        ]

        return {
            "predicted_class_id": pred_class_id,
            "class_name": class_name,
            "verification_status": verification_status,
            "is_malicious": is_malicious,
            "category": tax_info.get("category", "Misbehavior"),
            "severity": tax_info.get("severity", "CRITICAL" if is_malicious else "NONE"),
            "confidence_pct": round(confidence, 2),
            "anomaly_score": round(anomaly_score, 4),
            "inference_latency_ms": round(t_elapsed_ms, 3),
            "model_used": model_key,
            "top_candidates": top_candidates,
            "action": "Automated Revocation & Quarantine Triggered" if is_malicious else "Forwarded to Safety Application",
            "vehicle_id": str(packet.get("vehicle_id") or packet.get("sender_id") or packet.get("senderPseudo") or "0xV2X-NODE"),
            "timestamp": str(packet.get("timestamp") or time.strftime("%H:%M:%S")),
        }

    def predict_batch(self, packets: List[Dict[str, Any]], model_type: Optional[str] = None) -> Dict[str, Any]:
        """Run vectorized inference on multiple BSM packets simultaneously."""
        if not self.is_loaded:
            if not self.load_artifacts():
                raise RuntimeError("Model is not loaded: " + str(self.load_error))

        if not packets:
            return {
                "total_packets": 0,
                "normal_packets": 0,
                "malicious_packets": 0,
                "total_latency_ms": 0.0,
                "avg_latency_per_sample_ms": 0.0,
                "throughput_samples_per_second": 0.0,
                "predictions": [],
            }

        model_key, clf = self._resolve_model(model_type)
        t0 = time.perf_counter()

        # Reset temporary batch trackers per pseudonym if sendTime is present so batch trajectories align cleanly
        batch_histories: Dict[str, Deque[Dict[str, float]]] = {}
        feature_matrix = []
        for p in packets:
            veh_key = str(p.get("senderPseudo") or p.get("vehicle_id") or p.get("sender_id") or "").strip()
            if veh_key:
                if veh_key not in batch_histories:
                    batch_histories[veh_key] = deque(maxlen=5)
                feat = extract_features_from_dict(p, history=batch_histories[veh_key])
            else:
                feat = extract_features_from_dict(p, history=None)
            feature_matrix.append(feat)

        X_raw = np.nan_to_num(np.array(feature_matrix, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        scaler = self._resolve_scaler(model_key)
        X_scaled = scaler.transform(X_raw)

        pred_classes = clf.predict(X_scaled)
        prob_matrix = clf.predict_proba(X_scaled)
        classes_arr = [int(c) for c in getattr(clf, "classes_", range(len(self.class_mapping)))]
        normal_idx = classes_arr.index(0) if 0 in classes_arr else 0

        total_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        avg_latency_ms = total_elapsed_ms / len(packets)

        results = []
        malicious_count = 0
        normal_count = 0

        for i, (pred_id, probs) in enumerate(zip(pred_classes, prob_matrix)):
            p_dict = packets[i]
            cid = int(pred_id)
            is_mal = (cid != 0)
            if is_mal:
                malicious_count += 1
            else:
                normal_count += 1

            tax_info = VEREMI_ATTACK_MAPPING.get(cid, {
                "name": self.class_mapping.get(cid, f"Class {cid}"),
                "category": "Misbehavior" if is_mal else "Normal",
                "severity": "HIGH" if is_mal else "NONE"
            })
            cname = self.class_mapping.get(cid) or tax_info.get("name", f"Class {cid}")
            cid_idx = classes_arr.index(cid) if cid in classes_arr else 0
            p_cid = float(probs[cid_idx]) if cid_idx < len(probs) else 0.0
            p_normal = float(probs[normal_idx]) if normal_idx < len(probs) else 0.0

            results.append({
                "packet_index": i,
                "predicted_class_id": cid,
                "class_name": cname,
                "verification_status": "MALICIOUS" if is_mal else "VERIFIED",
                "is_malicious": is_mal,
                "category": tax_info.get("category", "Normal"),
                "severity": tax_info.get("severity", "NONE"),
                "confidence_pct": round(p_cid * 100.0, 2),
                "anomaly_score": round(float(max(0.0, min(1.0, 1.0 - p_normal))), 4),
                "vehicle_id": str(p_dict.get("vehicle_id") or p_dict.get("sender_id") or p_dict.get("senderPseudo") or f"0xVEH-{i:03d}"),
            })

        return {
            "total_packets": len(packets),
            "normal_packets": normal_count,
            "malicious_packets": malicious_count,
            "total_latency_ms": round(total_elapsed_ms, 2),
            "avg_latency_per_sample_ms": round(avg_latency_ms, 4),
            "throughput_samples_per_second": round(len(packets) / (total_elapsed_ms / 1000.0), 1) if total_elapsed_ms > 0 else 0.0,
            "model_used": model_key,
            "predictions": results,
        }


# Global singleton instance
model_service = ModelService()
