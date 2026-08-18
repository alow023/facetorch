import os
from pathlib import Path

import hydra
import pandas as pd
import matplotlib.pyplot as plt
import traceback

from tqdm import tqdm
from omegaconf import DictConfig

from facetorch import FaceAnalyzer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from PIL import Image
def convert_images_to_rgb(folder):
    for filename in os.listdir(folder):

        if filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):

            path = os.path.join(folder, filename)

            try:
                im = Image.open(path)

                if im.mode != "RGB":
                    print(f"Converting {filename}: {im.mode} -> RGB")
                    im = im.convert("RGB")
                    im.save(path)

            except Exception as e:
                print(f"Could not convert {filename}: {e}")

folder = r"C:\arissa\Deepfake detection\Data\test"

for subfolder in os.listdir(folder):

    subfolder_path = os.path.join(folder, subfolder)

    if not os.path.isdir(subfolder_path):
        continue

    # Convert WEBP to PNG
    for filename in os.listdir(subfolder_path):

        if filename.lower().endswith(".webp"):

            path = os.path.join(subfolder_path, filename)

            try:
                im = Image.open(path).convert("RGB")

                new_name = os.path.splitext(filename)[0] + ".png"
                new_path = os.path.join(subfolder_path, new_name)

                im.save(new_path, "PNG")

                print(f"Converted {filename} -> {new_name}")

            except Exception as e:
                print(f"Could not convert {filename}: {e}")

    # Convert all PNG/JPG/JPEG images to RGB
    convert_images_to_rgb(subfolder_path)


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png"
}

VISUALIZATION_FOLDER = "facetorch_visualisations"
OUTPUT_FILE = "facetorch_results.xlsx"

CHECKPOINT_INTERVAL = 2000

os.makedirs(
    VISUALIZATION_FOLDER,
    exist_ok=True
)




def save_checkpoint(
    results,
    output_file
):
    """
    Save the accumulated results to the SAME Excel file.

    Predictions:
        Appends/updates the complete accumulated dataset.

    Metrics:
        Recalculated using ALL accumulated results.

    Class Summary:
        Recalculated using ALL accumulated results.

    Misclassified Images:
        Recalculated using ALL accumulated results.
    """

    print("\n========================================")
    print("Saving checkpoint...")
    print("========================================")

    # ======================================================
    # ALL RESULTS SO FAR
    # ======================================================

    df = pd.DataFrame(results)

    if df.empty:
        print("No results to save.")
        return

    # ======================================================
    # REBUILD METRICS FROM ALL RESULTS
    # ======================================================

    valid_df = df[
        df["Prediction"] != "No Face"
    ].copy()

    if len(valid_df) > 0:

        y_true = (
            valid_df["Ground Truth"]
            .map({
                "Real": 0,
                "Fake": 1
            })
            .tolist()
        )

        y_pred = (
            valid_df["Prediction"]
            .map({
                "Real": 0,
                "Fake": 1
            })
            .tolist()
        )

        accuracy = accuracy_score(
            y_true,
            y_pred
        )

        precision = precision_score(
            y_true,
            y_pred,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            y_pred,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            y_pred,
            zero_division=0
        )

        cm = confusion_matrix(
            y_true,
            y_pred
        )

    else:

        accuracy = 0
        precision = 0
        recall = 0
        f1 = 0

        cm = [[0, 0], [0, 0]]

    # ======================================================
    # METRICS DATAFRAME
    # ======================================================

    metrics_df = pd.DataFrame({

        "Metric": [
            "Images Processed",
            "Images With Faces",
            "Images With No Face",
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ],

        "Value": [
            len(df),
            len(valid_df),
            len(df) - len(valid_df),
            accuracy,
            precision,
            recall,
            f1
        ]

    })

    # ======================================================
    # CONFUSION MATRIX
    # ======================================================

    confusion_df = pd.DataFrame(

        cm,

        index=[
            "Actual REAL",
            "Actual FAKE"
        ],

        columns=[
            "Predicted REAL",
            "Predicted FAKE"
        ]

    )

    # ======================================================
    # CLASS SUMMARY
    # ======================================================

    class_rows = []

    for class_name in ["Real", "Fake"]:

        class_df = df[
            df["Ground Truth"] == class_name
        ]

        total = len(class_df)

        correct = (
            class_df["Correct"]
            .fillna(False)
            .astype(bool)
            .sum()
        )

        accuracy_class = (
            correct / total
            if total > 0
            else 0
        )

        class_rows.append({

            "Class": class_name,

            "Images": total,

            "Correct": correct,

            "Incorrect": total - correct,

            "Accuracy": round(
                accuracy_class,
                4
            )

        })

    class_summary_df = pd.DataFrame(
        class_rows
    )

    # ======================================================
    # MISCLASSIFIED IMAGES
    # ======================================================

    misclassified_df = df[
        df["Correct"] == False
    ].copy()

    # ======================================================
    # WRITE TO SAME EXCEL FILE
    # ======================================================

    with pd.ExcelWriter(
        output_file,
        engine="openpyxl",
        mode="w"
    ) as writer:

        # ----------------------------------------------
        # Predictions
        # ----------------------------------------------

        df.to_excel(
            writer,
            sheet_name="Predictions",
            index=False
        )

        # ----------------------------------------------
        # Metrics
        # ----------------------------------------------

        metrics_df.to_excel(
            writer,
            sheet_name="Metrics",
            index=False,
            startrow=0
        )

        confusion_df.to_excel(
            writer,
            sheet_name="Metrics",
            startrow=10
        )

        # ----------------------------------------------
        # Class Summary
        # ----------------------------------------------

        class_summary_df.to_excel(
            writer,
            sheet_name="Class Summary",
            index=False
        )

        # ----------------------------------------------
        # Misclassified Images
        # ----------------------------------------------

        misclassified_df.to_excel(
            writer,
            sheet_name="Misclassified Images",
            index=False
        )

    print(
        f"Checkpoint saved: "
        f"{len(df):,} images"
    )

    print(
        f"Accuracy so far: "
        f"{accuracy:.4f}"
    )

    print(
        f"Precision so far: "
        f"{precision:.4f}"
    )

    print(
        f"Recall so far: "
        f"{recall:.4f}"
    )

    print(
        f"F1 so far: "
        f"{f1:.4f}"
    )


@hydra.main(
    version_base=None,
    config_path="conf",
    config_name="config"
)

def main(cfg: DictConfig):

    analyzer = FaceAnalyzer(cfg.analyzer)

    test_root = Path(
        r"C:\arissa\Deepfake detection\Data\test"
    )

    print("\n========================================")
    print("Starting Evaluation")
    print("========================================")

        # ======================================================
    # LOAD EXISTING RESULTS
    # ======================================================

    results = []

    if os.path.exists(OUTPUT_FILE):

        print("\n========================================")
        print("Existing results file found")
        print("Loading previous results...")
        print("========================================")

        try:

            previous_df = pd.read_excel(
                OUTPUT_FILE,
                sheet_name="Predictions"
            )

            results = previous_df.to_dict(
                "records"
            )

            print(
                f"Loaded {len(results):,} "
                f"previously processed images"
            )

        except Exception as e:

            print(
                "\nCould not load previous results."
            )

            print(e)

            print(
                "\nStarting with an empty results set."
            )

            results = []

    else:

        print(
            "\nNo existing results file found."
        )

        print(
            "Starting evaluation from beginning."
        )

    processed_images = {

        (
            str(row["Class"]),
            str(row["Filename"])
        )

        for row in results
    }

    print(
        f"Images already processed: "
        f"{len(processed_images):,}"
    )

    # ======================================================
    # PROCESS IMAGES
    # ======================================================

    images_since_checkpoint = 0

    for class_name in ["real", "fake"]:

        folder = test_root / class_name

        print("FOLDER:", folder)
        print("TOTAL FILES:", len(list(folder.iterdir())))
        print("JPEG FILES:", len(list(folder.glob("*.jpeg"))))

        if not folder.exists():

            print(
                f"\nWARNING: Folder not found: {folder}"
            )

            continue

        ground_truth = class_name.capitalize()

        actual = (
            0
            if class_name == "real"
            else 1
        )

        print(
            f"\nProcessing {ground_truth}"
        )

        image_paths = [
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        image_paths = sorted(set(image_paths))

        print(f"Found {len(image_paths)} images")


        # ==================================================
        # PROCESS EACH IMAGE
        # ==================================================

        for image_path in tqdm(
            image_paths,
            desc=ground_truth
        ):

            # ==============================================
            # CHECK IF IMAGE WAS ALREADY PROCESSED
            # ==============================================

            image_key = (
                ground_truth,
                image_path.name
            )

            if image_key in processed_images:

                continue

            # ==============================================
            # RUN FACETORCH
            # ==============================================

            try:

                response = analyzer.run(
                    image_source=str(image_path),
                    batch_size=1,
                    return_img_data=False,
                    include_tensors=False,
                )

            except Exception:

                print(
                    f"\nFailed: {image_path.name}"
                )

                traceback.print_exc()

                continue

            # ==============================================
            # NO FACE DETECTED
            # ==============================================

            if len(response.faces) == 0:

                results.append({

                    "Class": ground_truth,

                    "Filename": image_path.name,

                    "Ground Truth": ground_truth,

                    "Prediction": "No Face",

                    "Confidence": None,

                    "Correct": False

                })

            # ==============================================
            # FACE DETECTED
            # ==============================================

            else:

                face = response.faces[0]

                deepfake = face.preds["deepfake"]

                prediction = deepfake.label

                pred_label = prediction.capitalize()

                # Your Facetorch output currently has
                # empty logits, so confidence remains None.

                confidence = None

                if pred_label == "Real":

                    pred = 0

                else:

                    pred = 1

                correct = (
                    pred == actual
                )

                results.append({

                    "Class": ground_truth,

                    "Filename": image_path.name,

                    "Ground Truth": ground_truth,

                    "Prediction": pred_label,

                    "Confidence": confidence,

                    "Correct": correct

                })

            # ==============================================
            # MARK IMAGE AS PROCESSED
            # ==============================================

            processed_images.add(
                image_key
            )

            images_since_checkpoint += 1

            # ==============================================
            # SAVE EVERY 2,000 IMAGES
            # ==============================================

            if (
                images_since_checkpoint
                >= CHECKPOINT_INTERVAL
            ):

                save_checkpoint(
                    results,
                    OUTPUT_FILE
                )

                images_since_checkpoint = 0

    # ======================================================
    # FINAL SAVE
    # ======================================================

    if len(results) > 0:

        save_checkpoint(
            results,
            OUTPUT_FILE
        )

    print("\n========================================")
    print("Evaluation Complete")
    print("========================================")

    print(
        f"Total images processed: "
        f"{len(results):,}"
    )

    print(
        f"\nExcel file saved as:"
    )

    print(
        os.path.abspath(OUTPUT_FILE)
    )

    print(
        f"\nVisualisations saved to:"
    )

    print(
        os.path.abspath(VISUALIZATION_FOLDER)
    )

if __name__ == "__main__":
    main()

# ============================================================
# VISUALISATIONS
# ============================================================

def create_visualisations():

    print("\n========================================")
    print("Creating Visualisations")
    print("========================================")

    # --------------------------------------------------------
    # Load prediction results
    # --------------------------------------------------------

    if not os.path.exists(OUTPUT_FILE):

        print(
            f"Cannot create visualisations because "
            f"{OUTPUT_FILE} was not found."
        )

        return

    try:

        df = pd.read_excel(
            OUTPUT_FILE,
            sheet_name="Predictions"
        )

    except Exception as e:

        print(
            f"Could not read {OUTPUT_FILE}: {e}"
        )

        return

    if df.empty:

        print("No prediction results available.")

        return

    # --------------------------------------------------------
    # Make sure visualisation folder exists
    # --------------------------------------------------------

    os.makedirs(
        VISUALIZATION_FOLDER,
        exist_ok=True
    )

    # ========================================================
    # 1. CONFUSION MATRIX
    # ========================================================

    valid_df = df[
        df["Prediction"].isin(["Real", "Fake"])
    ].copy()

    if len(valid_df) > 0:

        y_true = valid_df[
            "Ground Truth"
        ].map({
            "Real": 0,
            "Fake": 1
        })

        y_pred = valid_df[
            "Prediction"
        ].map({
            "Real": 0,
            "Fake": 1
        })

        cm = confusion_matrix(
            y_true,
            y_pred
        )

        plt.figure(
            figsize=(6, 5)
        )

        plt.imshow(
            cm,
            interpolation="nearest"
        )

        plt.title(
            "Confusion Matrix"
        )

        plt.colorbar()

        plt.xticks(
            [0, 1],
            ["REAL", "FAKE"]
        )

        plt.yticks(
            [0, 1],
            ["REAL", "FAKE"]
        )

        plt.xlabel(
            "Predicted Label"
        )

        plt.ylabel(
            "True Label"
        )

        # Put numbers inside the cells

        for i in range(cm.shape[0]):

            for j in range(cm.shape[1]):

                plt.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center"
                )

        plt.tight_layout()

        confusion_path = os.path.join(
            VISUALIZATION_FOLDER,
            "confusion_matrix.png"
        )

        plt.savefig(
            confusion_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(
            f"Saved: {confusion_path}"
        )

    # ========================================================
    # 2. CORRECT VS INCORRECT
    # ========================================================

    correct_count = (
        df["Correct"]
        .fillna(False)
        .astype(bool)
        .sum()
    )

    incorrect_count = (
        len(df)
        - correct_count
    )

    plt.figure(
        figsize=(6, 5)
    )

    plt.bar(
        ["Correct", "Incorrect"],
        [
            correct_count,
            incorrect_count
        ]
    )

    plt.title(
        "Correct vs Incorrect Predictions"
    )

    plt.ylabel(
        "Number of Images"
    )

    plt.tight_layout()

    correct_path = os.path.join(
        VISUALIZATION_FOLDER,
        "correct_vs_incorrect.png"
    )

    plt.savefig(
        correct_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Saved: {correct_path}"
    )

    # ========================================================
    # 3. CONFIDENCE DISTRIBUTION
    # ========================================================

    confidence_df = df[
        df["Confidence"].notna()
    ].copy()

    if len(confidence_df) > 0:

        confidence_values = (
            pd.to_numeric(
                confidence_df["Confidence"],
                errors="coerce"
            )
            .dropna()
        )

        if len(confidence_values) > 0:

            plt.figure(
                figsize=(7, 5)
            )

            plt.hist(
                confidence_values,
                bins=20
            )

            plt.title(
                "Prediction Confidence Distribution"
            )

            plt.xlabel(
                "Prediction Confidence"
            )

            plt.ylabel(
                "Number of Images"
            )

            plt.tight_layout()

            confidence_path = os.path.join(
                VISUALIZATION_FOLDER,
                "confidence_distribution.png"
            )

            plt.savefig(
                confidence_path,
                dpi=300,
                bbox_inches="tight"
            )

            plt.close()

            print(
                f"Saved: {confidence_path}"
            )

        else:

            print(
                "No numeric confidence values found."
            )

    else:

        print(
            "No confidence values available. "
            "Confidence distribution was not created."
        )

    # ========================================================
    # FINISHED
    # ========================================================

    print("\n========================================")
    print("Visualisations Complete")
    print("========================================")

    print(
        f"Visualisations saved to: "
        f"{os.path.abspath(VISUALIZATION_FOLDER)}"
    )


# ============================================================
# CREATE VISUALISATIONS AFTER EVALUATION
# ============================================================

if __name__ == "__main__":

    create_visualisations()