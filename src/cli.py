import argparse
import sys
from pathlib import Path

from src.config import PipelineConfig
from src.pipeline import RecognitionPipeline
from src.registration import try_match_with_replacements


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aircraft registration number OCR utility"
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Path to input image or directory",
    )
    parser.add_argument(
        "-i",
        "--input",
        dest="input_flag",
        help="Path to input image or directory",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output directory for .txt files (default: same as input)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode: show all detected text candidates",
    )
    return parser.parse_args()


def extract_coordinates(polygons: list, index: int) -> tuple[int, int]:
    poly = polygons[index]
    return int(poly[0][0]), int(poly[0][1])


def process_single_candidate(
    text: str,
    det_score: float,
    rec_score: float,
    polygons: list,
    index: int,
    debug: bool,
) -> tuple[str | None, tuple[int, int] | None]:
    matched_text, is_valid = try_match_with_replacements(text)

    if debug:
        status = "VALID" if is_valid else "INVALID"
        if is_valid and matched_text != text:
            status += f" (corrected from '{text}')"
        print(
            f"{index + 1}: '{text}' det={det_score:.2f} rec={rec_score:.2f} [{status}]"
        )

    if is_valid:
        coords = extract_coordinates(polygons, index)
        return matched_text, coords
    return None, None


def process_image(
    image_path: str,
    pipeline: RecognitionPipeline,
    debug: bool = False,
) -> tuple[list[str], list[tuple[int, int]]]:
    try:
        result = pipeline.run(image_path, save=debug)
    except FileNotFoundError as e:
        if debug:
            print(f"Error: {e}", file=sys.stderr)
        return [], []

    if debug:
        print(f"Input: {image_path}")
        print(f"Detection time: {result.det_time:.3f} seconds")
        print(f"Recognition time: {result.rec_time:.3f} seconds")
        print(f"Total time: {result.total_time:.3f} seconds")
        print("\nAll detected text candidates:")

        if len(result.rec_texts) == 0:
            print("No text detected")

    valid_registrations = []
    coordinates = []

    for i, text in enumerate(result.rec_texts):
        det_score = result.det_scores[i]
        rec_score = result.rec_scores[i]

        reg, coords = process_single_candidate(
            text, det_score, rec_score, result.polygons, i, debug
        )

        if reg and coords:
            valid_registrations.append(reg)
            coordinates.append(coords)

    return valid_registrations, coordinates


def save_results(
    image_path: str,
    registrations: list[str],
    coordinates: list[tuple[int, int]],
    output_dir: str | None = None,
    debug: bool = False,
) -> None:
    path = Path(image_path)
    if output_dir:
        output_path = Path(output_dir) / f"{path.stem}.txt"
    else:
        output_path = path.parent / f"{path.stem}.txt"

    with open(output_path, "w") as f:
        for reg, (x, y) in zip(registrations, coordinates):
            f.write(f"{reg},{x},{y}\n")

    if debug and registrations:
        print(f"Results saved to: {output_path}")


def run_single(
    image_path: str,
    pipeline: RecognitionPipeline,
    output_dir: str | None = None,
    debug: bool = False,
) -> None:
    registrations, coordinates = process_image(image_path, pipeline, debug)
    save_results(image_path, registrations, coordinates, output_dir, debug)


def get_image_files(directory: Path) -> list[Path]:
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
    return sorted(
        f
        for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in image_extensions
    )


def run_batch(
    directory: str,
    pipeline: RecognitionPipeline,
    output_dir: str | None = None,
    debug: bool = False,
) -> None:
    dir_path = Path(directory)
    if not dir_path.is_dir():
        if debug:
            print(f"Error: '{directory}' is not a valid directory", file=sys.stderr)
        sys.exit(1)

    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    image_files = get_image_files(dir_path)

    if not image_files:
        if debug:
            print(f"No image files found in '{directory}'")
        return

    if debug:
        print(f"Found {len(image_files)} images in '{directory}'")

    for i, image_file in enumerate(image_files, start=1):
        if debug:
            print(f"\n[{i}/{len(image_files)}] Processing: {image_file.name}")
        registrations, coordinates = process_image(str(image_file), pipeline, debug)
        save_results(str(image_file), registrations, coordinates, output_dir, debug)


def get_input_path(args: argparse.Namespace) -> str:
    input_path = args.input_flag or args.input
    if not input_path:
        print("Error: input path is required", file=sys.stderr)
        sys.exit(1)
    return input_path


def run() -> None:
    args = parse_args()
    input_path = get_input_path(args)

    config = PipelineConfig(plane_first=True, filter_small=True)
    pipeline = RecognitionPipeline(config)

    input_path_obj = Path(input_path)

    if input_path_obj.is_dir():
        run_batch(input_path, pipeline, args.output, args.debug)
    elif input_path_obj.is_file():
        run_single(input_path, pipeline, args.output, args.debug)
    else:
        if args.debug:
            print(
                f"Error: '{input_path}' is not a valid file or directory",
                file=sys.stderr,
            )
        sys.exit(1)
