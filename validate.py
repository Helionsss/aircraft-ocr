#!/usr/bin/env python3

import random
from pathlib import Path

from src.config import PipelineConfig
from src.pipeline import RecognitionPipeline
from src.registration import try_match_with_replacements


def main() -> None:
    data_dir = Path("./data")
    images = list(data_dir.glob("*.jpg")) + list(data_dir.glob("*.png"))

    if not images:
        print("No images found in ./data")
        return

    sample_size = min(50, len(images))
    sample = random.sample(images, sample_size)

    print(f"Testing on {sample_size} random images from {len(images)} total")

    config = PipelineConfig(plane_first=True, filter_small=True)
    pipeline = RecognitionPipeline(config)

    results = []
    total_time = 0.0

    for i, img_path in enumerate(sample, 1):
        print(f"\n[{i}/{sample_size}] {img_path.name}")
        print("-" * 80)

        try:
            result = pipeline.run(str(img_path))
            total_time += result.total_time

            print(
                f"Time: {result.total_time:.3f}s "
                f"(det: {result.det_time:.3f}s, rec: {result.rec_time:.3f}s)"
            )
            print(f"All detected texts: {result.rec_texts}")

            valid_registrations = []
            for text in result.rec_texts:
                matched_text, is_valid = try_match_with_replacements(text)
                if is_valid:
                    valid_registrations.append(matched_text)

            if valid_registrations:
                registration = valid_registrations[0]
                print(f"Registration: {registration}")
                print("Valid: True")

                results.append(
                    {
                        "image": img_path.name,
                        "registration": registration,
                        "valid": True,
                        "time": result.total_time,
                    }
                )
            else:
                print("Registration: NOT FOUND")
                results.append(
                    {
                        "image": img_path.name,
                        "registration": None,
                        "valid": False,
                        "time": result.total_time,
                    }
                )

        except Exception as e:
            print(f"ERROR: {e}")
            results.append(
                {
                    "image": img_path.name,
                    "registration": None,
                    "valid": False,
                    "time": 0,
                    "error": str(e),
                }
            )

    print()

    found = sum(1 for r in results if r["registration"])
    valid = sum(1 for r in results if r["valid"])
    avg_time = total_time / len(results) if results else 0

    print(f"Images processed: {len(results)}")
    print(
        f"Registrations found: {found}/{len(results)} "
        f"({found / len(results) * 100:.1f}%)"
    )
    print(
        f"Valid registrations: {valid}/{len(results)} "
        f"({valid / len(results) * 100:.1f}%)"
    )
    print(f"Average time: {avg_time:.3f}s")
    print(f"Max time: {max(r['time'] for r in results):.3f}s")
    print(f"Min time: {min(r['time'] for r in results):.3f}s")

    print("\nDetailed results:")
    for r in results:
        status = "✓" if r["valid"] else "✗"
        reg = r["registration"] or "NOT FOUND"
        print(f"{status} {r['image']:30s} {reg:15s} {r['time']:.3f}s")


if __name__ == "__main__":
    main()
