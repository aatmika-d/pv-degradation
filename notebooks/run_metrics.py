import sys

sys.path.insert(0, ".")

import numpy as np

from src.training.metrics import main


def _fmt(v: float) -> str:
    if isinstance(v, float) and np.isnan(v):
        return "N/A"
    return f"{v:.6f}"


if __name__ == "__main__":
    results = main()

    print("\n" + "=" * 72)
    print("THESIS-READY METRICS SUMMARY TABLE")
    print("=" * 72)
    print(f"{'Metric':40s} | {'Value':>20s}")
    print("-" * 72)
    print(f"{'MAE':40s} | {_fmt(results['mae']):>20s}")
    print(f"{'RMSE':40s} | {_fmt(results['rmse']):>20s}")
    print(f"{'R2 Score':40s} | {_fmt(results['r2']):>20s}")
    print(f"{'MAPE (%)':40s} | {_fmt(results['mape']):>20s}")
    print(f"{'Fault Accuracy':40s} | {_fmt(results['accuracy']):>20s}")
    print(f"{'Fault F1 (weighted)':40s} | {_fmt(results['f1_weighted']):>20s}")
    print("-" * 72)
    print("Per-class Fault Accuracy")
    for cls_name, cls_acc in results["per_class_accuracy"].items():
        print(f"  - {cls_name:34s} : {_fmt(cls_acc)}")
    print("-" * 72)
    print("Mean ADI per Predicted Fault Class")
    for cls_name, cls_adi in results["adi_mean_per_class"].items():
        print(f"  - {cls_name:34s} : {_fmt(cls_adi)}")
    print("-" * 72)
    mc = results["maintenance_counts"]
    print("Maintenance Recommendation Distribution")
    print(f"  - red   : {mc['red']}")
    print(f"  - orange: {mc['orange']}")
    print(f"  - green : {mc['green']}")
    print("=" * 72)
    print(f"Saved artifacts directory: {results['outputs_dir']}")

