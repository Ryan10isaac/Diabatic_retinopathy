import csv
from collections import Counter
from pathlib import Path


def load_grade_map(csv_path: Path) -> dict[str, int]:
    """Load image id -> diagnosis grade from common Kaggle DR CSV formats."""
    grade_map: dict[str, int] = {}
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        headers = set(reader.fieldnames or [])
        if {"id_code", "diagnosis"}.issubset(headers):
            id_key, label_key = "id_code", "diagnosis"
        elif {"image", "level"}.issubset(headers):
            id_key, label_key = "image", "level"
        else:
            raise ValueError(
                "CSV must contain either columns (id_code, diagnosis) "
                "or (image, level)"
            )
        for row in reader:
            image_id = (row.get(id_key) or "").strip()
            grade_raw = (row.get(label_key) or "").strip()
            if not image_id:
                continue
            try:
                grade_map[image_id] = int(grade_raw)
            except ValueError:
                continue
    return grade_map


def stem_to_id(name: str) -> str:
    # EyePACS filenames are often like 12345_left.jpeg. CSV id is 12345_left.
    return Path(name).stem


def get_grade_counter(folder: Path, grade_map: dict[str, int]) -> tuple[Counter, list[str]]:
    grade_counter = Counter()
    missing_ids: list[str] = []
    for img in folder.glob("*.jpeg"):
        image_id = stem_to_id(img.name)
        grade = grade_map.get(image_id)
        if grade is None:
            missing_ids.append(image_id)
            continue
        grade_counter[grade] += 1
    return grade_counter, missing_ids


def print_grade_report(title: str, grade_counter: Counter, missing_ids: list[str]) -> None:
    required = {1, 2, 3, 4}
    present = {g for g in grade_counter if g in required}
    missing_grades = sorted(required - present)

    print(f"\n{title}")
    print("-" * len(title))
    if not grade_counter:
        print("No matched images found.")
    for g in sorted(grade_counter):
        print(f"  Grade {g}: {grade_counter[g]}")

    if missing_ids:
        print(f"Warning: {len(missing_ids)} images not found in CSV labels.")

    if missing_grades:
        print(f"Result: NOT complete. Missing grades in symptoms: {missing_grades}")
    else:
        print("Result: COMPLETE. Symptoms contains all grades 1,2,3,4.")


def main() -> None:
    root = Path(__file__).resolve().parent
    train_symptoms_dir = root / "dataset" / "train" / "symptoms"
    test_symptoms_dir = root / "dataset" / "test" / "symptoms"
    csv_path = root / "trainLabels.csv"

    if not train_symptoms_dir.exists():
        raise FileNotFoundError(f"Missing folder: {train_symptoms_dir}")
    if not test_symptoms_dir.exists():
        raise FileNotFoundError(f"Missing folder: {test_symptoms_dir}")
    if not csv_path.exists():
        raise FileNotFoundError(
            "Missing trainLabels.csv in project root. "
            "Download trainLabels.csv.zip from Kaggle DR competition and extract it here."
        )

    grade_map = load_grade_map(csv_path)
    train_counter, train_missing = get_grade_counter(train_symptoms_dir, grade_map)
    test_counter, test_missing = get_grade_counter(test_symptoms_dir, grade_map)

    print_grade_report("Train symptoms grade distribution (from trainLabels.csv):", train_counter, train_missing)
    print_grade_report("Test symptoms grade distribution (from trainLabels.csv):", test_counter, test_missing)


if __name__ == "__main__":
    main()
