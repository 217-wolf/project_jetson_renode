import csv
import yaml

from research.detection_benchmark.paths import CONFIG_PATH, REPORTS_DIR, RESULTS_CSV, resolve
from research.detection_benchmark.runners.yolo_runner import YOLOBenchmarkRunner

def load_config():

    with open(CONFIG_PATH, encoding="utf-8") as file:
        return yaml.safe_load(file)


def main():

    config = load_config()
    experiments = config["experiments"]
    dataset = resolve(config["dataset"]["path"])
    results = []
    settings = config["settings"]
    labels_dir = config["dataset"].get("labels")
    labels_dir = resolve(labels_dir) if labels_dir else None

    for experiment in experiments:

        experiment_name = experiment["name"]
        model_path = experiment["model"]
        image_size = experiment["imgsz"]
        print(f"\nTesting {experiment_name}")

        runner = YOLOBenchmarkRunner(
            str(resolve(model_path)),
            confidence=settings["confidence"],
            image_size=image_size,
            labels_dir=labels_dir,
            iou_threshold=settings["iou_threshold"]
        )

        result = runner.run(dataset)
        result["experiment"] = experiment_name
        result["model_path"] = model_path
        result["dataset"] = config["dataset"]["name"]
        result["imgsz"] = image_size
        result["confidence_threshold"] = settings["confidence"]
        result["iou_threshold"] = settings["iou_threshold"]
        results.append(result)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_CSV, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nSaved:", RESULTS_CSV)

if __name__ == "__main__":
    main()