"""
Main script for video processing with Phantom.
This script runs the full Phantom pipeline to convert human hands to robot hands.

Usage:
    cd /disk2/phantom/phantom
    uv run python phantom_main.py

Input:
    - MP4 video file only (e.g., data/raw/epic/0/video_L.mp4)

Output:
    - Converted MP4 with robot hands (results/0.mp4)
    - Intermediate processing files in data/processed/epic/0/:
        - bbox_processor/: Hand bounding boxes
        - hand_processor/: 2D/3D hand pose data
        - segmentation_processor/: Arm/hand segmentation masks
        - action_processor/: Robot actions
        - smoothing_processor/: Smoothed actions
        - inpaint_processor/: Inpainted videos and training data
"""

import shutil
import numpy as np
import mediapy as media
import os
from typing import Optional
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
import tempfile
import logging

from phantom.process_data import main as process_data_main

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


class PhantomProcessor:
    """Class for processing videos with Phantom pipeline (human to robot hand conversion)."""

    def __init__(
        self,
        video_path: str,
        output_dir: str = "results",
        keep_temp_files: bool = False,
    ):
        """
        Initialize PhantomProcessor.

        Args:
            video_path: Direct path to the video file to process.
            output_dir: Directory to save final output video.
            keep_temp_files: If True, don't delete temporary processing files (useful for debugging).
        """
        self.video_path = video_path
        self.output_dir = output_dir
        self.keep_temp_files = keep_temp_files

        # Validate input
        if not os.path.exists(self.video_path):
            raise FileNotFoundError(f"Video file not found: {self.video_path}")

        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)

        # Create a temporary directory for processed data
        if keep_temp_files:
            # Use a persistent directory in the output folder
            self.processed_data_root_dir = os.path.join(
                self.output_dir, f"temp_{os.path.basename(video_path).split('.')[0]}"
            )
            os.makedirs(self.processed_data_root_dir, exist_ok=True)
            self.temp_dir = None
        else:
            # Use a temporary directory that will be cleaned up
            self.temp_dir = tempfile.TemporaryDirectory(prefix="phantom_")
            self.processed_data_root_dir = self.temp_dir.name

    def create_config(self, mode: str = "all") -> DictConfig:
        """
        Create Hydra configuration for processing.
        Automatically detects video resolution and adjusts settings accordingly.

        Args:
            mode: Processing mode ("all" for full pipeline or specific stages)

        Returns:
            DictConfig object
        """
        script_dir = os.path.dirname(os.path.realpath(__file__))
        camera_dir = os.path.join(script_dir, "camera")

        # Auto-detect video resolution and determine optimal settings
        video_info = self.get_video_info()
        width = video_info['width']
        height = video_info['height']

        # Determine if we should use square aspect ratio
        # Use square=False for 16:9 videos to preserve aspect ratio
        aspect_ratio = width / height
        use_square = abs(aspect_ratio - 1.0) < 0.1  # Close to 1:1 -> square

        # Set input resolution based on video height
        # This maintains aspect ratio while downsampling
        if height >= 720:
            input_resolution = 256  # For HD videos
        elif height >= 480:
            input_resolution = 256  # For SD videos
        else:
            input_resolution = height  # Use original height if already small

        logging.info(f"Video resolution: {width}x{height}")
        logging.info(f"Using input_resolution={input_resolution}, square={use_square}")
        logging.info(f"Expected processing width: {int(width/height*input_resolution)}x{input_resolution}")

        config = {
            "debug": False,
            "verbose": True,
            "skip_existing": False,
            "n_processes": 1,
            "data_root_dir": os.path.realpath(os.path.dirname(self.video_path)),
            "processed_data_root_dir": os.path.realpath(self.processed_data_root_dir),
            "video_path": os.path.realpath(self.video_path),
            "mode": mode,
            "debug_cameras": [],
            # Processing mode: RGB-only (MP4 input without depth data)
            "rgb_only": True,
            "epic": False,  # Don't use EPIC mode to avoid resolution constraints
            # Camera and robot configuration (auto-adjusted based on video)
            "input_resolution": input_resolution,
            "output_resolution": 256,
            "robot": "Kinova3",
            "gripper": "Robotiq85",
            "square": use_square,
            "bimanual_setup": "shoulders",
            "target_hand": "both",
            "constrained_hand": False,
            "depth_for_overlay": False,
            "render": False,
            "camera_intrinsics": os.path.join(
                camera_dir, "camera_intrinsics_epic.json"
            ),
            "camera_extrinsics": os.path.join(
                camera_dir, "camera_extrinsics_ego_bimanual_shoulders.json"
            ),
        }

        return OmegaConf.create(config)

    def process_video(
        self, mode: str = "all", save_path: Optional[str] = None
    ) -> Optional[str]:
        """
        Process video through Phantom pipeline.

        Args:
            mode: Processing mode. Options:
                - "all": Run full pipeline (bbox -> hand2d -> arm_segmentation -> action -> smoothing -> hand_inpaint -> robot_inpaint) [DEFAULT]
                - "robot_inpaint": Run only robot inpainting (requires previous stages to be completed)
                - Comma-separated modes: "bbox,hand2d,robot_inpaint"
            save_path: Optional custom path to save output video (overrides default)

        Returns:
            Path to output video file, or None if processing fails.
        """
        try:
            print("=" * 70)
            print("PHANTOM Pipeline - Human to Robot Hand Conversion")
            print("=" * 70)
            print(f"Input video: {self.video_path}")
            print(f"Processing mode: {mode}")
            print("=" * 70)

            # Create configuration
            cfg = self.create_config(mode=mode)

            # Run processing pipeline
            print("\nRunning Phantom processing pipeline...")
            process_data_main(cfg)

            # Find output video
            output_video = self._find_output_video()

            if output_video and os.path.exists(output_video):
                # Determine result path
                if save_path:
                    result_path = save_path
                else:
                    video_stem = os.path.splitext(os.path.basename(self.video_path))[0]
                    result_path = os.path.join(self.output_dir, f"{video_stem}.mp4")

                os.makedirs(os.path.dirname(result_path), exist_ok=True)

                print(f"\nConverting video to MP4 format...")

                import subprocess

                # Use ffmpeg to convert MKV to MP4
                cmd = [
                    "ffmpeg",
                    "-i",
                    str(output_video),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "23",
                    "-c:a",
                    "aac",
                    str(result_path),
                    "-y",
                ]

                result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode != 0:
                    # Fallback: just copy if ffmpeg fails
                    logging.warning(
                        f"ffmpeg conversion failed, copying file instead. Stderr: {result.stderr}"
                    )
                    shutil.copy(output_video, result_path)

                print(f"\n{'=' * 70}")
                print(f"Processing complete! Output saved to: {result_path}")
                print(f"{'=' * 70}")
                return result_path
            else:
                logging.error(
                    f"Output video not found. Expected in: {self.processed_data_root_dir}"
                )
                return None

        finally:
            # Ensure temporary directory is cleaned up (if using temp dir)
            if self.temp_dir is not None:
                self.temp_dir.cleanup()
                logging.info(f"Cleaned up temporary directory: {self.temp_dir.name}")
            elif self.keep_temp_files:
                logging.info(
                    f"Temporary files preserved in: {self.processed_data_root_dir}"
                )

    def _find_output_video(self) -> Optional[str]:
        """Find the output video from processing."""
        video_stem = os.path.splitext(os.path.basename(self.video_path))[0]
        inpaint_folder = os.path.join(
            self.processed_data_root_dir, video_stem, "inpaint_processor"
        )
        demo_folder = os.path.join(self.processed_data_root_dir, video_stem)

        # Possible output video names (in order of preference)
        # video_inpaint_overlay.mkv is the final output with robot hands drawn
        # video_human_inpaint.mkv is just the inpainted video without robot overlay
        candidates = [
            os.path.join(inpaint_folder, "video_inpaint_overlay.mkv"),
            os.path.join(
                demo_folder,
                f"video_overlay_{self.create_config().robot}_{self.create_config().bimanual_setup}.mkv",
            ),
            os.path.join(demo_folder, "video_overlay.mkv"),
            os.path.join(
                demo_folder, f"video_overlay_Kinova3_shoulders.mkv"
            ),  # Epic-specific naming
            os.path.join(inpaint_folder, "video_human_inpaint.mkv"),
        ]

        print(f"\nSearching for output video...")
        print(f"  Demo folder: {demo_folder}")
        print(f"  Inpaint folder: {inpaint_folder}")

        # List all files in demo folder for debugging
        if os.path.exists(demo_folder):
            print(f"\n  Files in demo folder:")
            for item in os.listdir(demo_folder):
                item_path = os.path.join(demo_folder, item)
                if os.path.isfile(item_path) and item.endswith((".mkv", ".mp4")):
                    print(f"    - {item}")

        if os.path.exists(inpaint_folder):
            print(f"\n  Files in inpaint folder:")
            for item in os.listdir(inpaint_folder):
                if item.endswith((".mkv", ".mp4")):
                    print(f"    - {item}")

        print(f"\n  Checking candidates:")
        for candidate in candidates:
            exists = os.path.exists(candidate)
            status = "✓ FOUND" if exists else "✗ Not found"
            print(f"    {status}: {os.path.basename(candidate)}")
            if exists:
                print(f"      Full path: {candidate}")
                return candidate

        logging.warning(
            f"Could not find output video in {self.processed_data_root_dir}"
        )
        return None

    def get_video_info(self) -> dict:
        """Get information about the input video."""
        video = media.read_video(str(self.video_path))
        frames = np.array(video)

        info = {
            "path": str(self.video_path),
            "n_frames": len(frames),
            "shape": frames.shape,
            "height": frames.shape[1],
            "width": frames.shape[2],
            "channels": frames.shape[3] if len(frames.shape) > 3 else 1,
        }

        return info


def process_video_batch(
    video_path_list: list[str],
    save_dir: str,
    mode: str = "all",
    keep_temp_files: bool = False,
):
    """
    Process multiple videos in batch.

    Args:
        video_path_list: List of input video paths
        save_dir: Directory to save the output videos
        mode: Processing mode (default: "all")
        keep_temp_files: If True, keep temporary processing files for debugging

    Returns:
        List of output paths
    """

    print(f"\n{'=' * 70}")
    print(f"BATCH PROCESSING: {len(video_path_list)} videos")
    print(f"{'=' * 70}\n")

    output_paths = []

    for video_path_str in tqdm(video_path_list, desc="Processing videos"):
        try:
            video_stem = os.path.splitext(os.path.basename(video_path_str))[0]
            save_path = os.path.join(save_dir, f"{video_stem}.mp4")

            processor = PhantomProcessor(
                video_path=video_path_str,
                output_dir=save_dir,
                keep_temp_files=keep_temp_files,
            )

            # Process video
            output_path = processor.process_video(mode=mode, save_path=save_path)
            output_paths.append(output_path)

        except Exception as e:
            logging.error(f"ERROR processing {video_path_str}: {e}", exc_info=True)
            output_paths.append(None)
            continue

    # Summary
    print(f"\n{'=' * 70}")
    print(f"BATCH PROCESSING COMPLETE")
    print(f"{'=' * 70}")
    successful = sum(1 for p in output_paths if p is not None)
    print(f"Successful: {successful}/{len(video_path_list)}")
    print(f"Failed: {len(video_path_list) - successful}/{len(video_path_list)}")

    return output_paths


def main():
    """Main function to run Phantom processing.

    Usage:
        For RGB-only processing (MP4 only, no depth):
            - Set rgb_only=True in create_config()
            - Use any MP4 file as input

        For EPIC-KITCHENS dataset:
            - Set epic=True in create_config()
            - Use EPIC dataset video files
    """
    import os

    # Build path relative to this script to be robust to CWD changes.
    script_dir = os.path.dirname(os.path.realpath(__file__))
    project_root = os.path.dirname(script_dir)

    # Video paths to process
    video_path_list = [
        # os.path.join(project_root, "data/raw/epic/1/video_L.mp4"),
        # os.path.join(project_root, "data/sora2/1/1_a_person_opening_a_drawer.mp4"),
        os.path.join(project_root, "data/raw/epic/0/video_L.mp4"),
    ]

    # Output save directory
    save_dir = os.path.join(project_root, "results", "sora2", "1")

    # Process videos
    # NOTE: Processing mode (rgb_only/epic) is configured in create_config()
    output_paths = process_video_batch(
        video_path_list=video_path_list, save_dir=save_dir, mode="all", keep_temp_files=False
    )
    print("Output paths:", output_paths)


if __name__ == "__main__":
    main()
