#!/usr/bin/env python3
"""
Script to copy images listed in a JSON file to a new folder.
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import List


def load_image_paths(json_file: Path) -> List[str]:
    """Load and extract all image paths from the JSON file."""
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    # Flatten the nested list structure
    image_paths = []
    for item in data:
        if isinstance(item, list):
            image_paths.extend(item)
        else:
            image_paths.append(item)
    
    return image_paths


def copy_images(image_paths: List[str], source_folder: Path, output_folder: Path):
    """Copy images from source folder to output folder."""
    # Create output folder if it doesn't exist
    output_folder.mkdir(parents=True, exist_ok=True)
    
    copied = 0
    missing = 0
    
    for img_path in image_paths:
        source_path = source_folder / img_path
        img_final_name = img_path.replace('/', '_')  # Replace slashes with underscores for final name, ensure no sub folders in output
        output_path = output_folder / img_final_name
        
        # Create subdirectories in output folder
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if source_path.exists():
            shutil.copy2(source_path, output_path)
            copied += 1
        else:
            print(f"Warning: Image not found: {source_path}")
            missing += 1
    
    print(f"\nSummary:")
    print(f"  Copied: {copied} images")
    print(f"  Missing: {missing} images")
    print(f"  Output folder: {output_folder}")


def main():
    parser = argparse.ArgumentParser(
        description="Copy images listed in a JSON file to a new folder."
    )
    parser.add_argument(
        "json_file",
        type=Path,
        help="Path to the JSON file containing image paths"
    )
    parser.add_argument(
        "image_folder",
        type=Path,
        help="Source folder containing the images"
    )
    parser.add_argument(
        "output_folder",
        type=Path,
        help="Destination folder for copied images"
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    if not args.json_file.exists():
        print(f"Error: JSON file not found: {args.json_file}")
        return 1
    
    if not args.image_folder.exists():
        print(f"Error: Image folder not found: {args.image_folder}")
        return 1
    
    # Load image paths from JSON
    print(f"Loading image paths from {args.json_file}...")
    image_paths = load_image_paths(args.json_file)
    print(f"Found {len(image_paths)} image paths")
    
    # Copy images
    print(f"\nCopying images from {args.image_folder} to {args.output_folder}...")
    copy_images(image_paths, args.image_folder, args.output_folder)
    
    return 0


if __name__ == "__main__":
    exit(main())
