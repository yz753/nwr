'''this aims to replicate the information in fig 1ci in the paper 10.1038/s41467-022-34465-5'''

# Allow direct execution with the existing local/Eddie environment.
import sys, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pynapple as nap
from pynwb import NWBHDF5IO
from nwr.units.plot import plot_heatmap
from nwr.units.group_units import (
    sort_by_raster_map,
    sort_by_ramps,
    sort_by_corr,
    sort_by_mean_activity_change,
)
from nwr.config import (
    local_project,
    local_nwb_path,
    local_ramps_classification_csv_path,
)
from nwr.plots.trials import label_trials


SORTERS = {
    "rastermap": sort_by_raster_map,
    "ramps": sort_by_ramps,
    "corr": sort_by_corr,
    "avg_activity": sort_by_mean_activity_change,
}

def parse_selection(value):
    """Parse comma-separated positive integers."""
    try:
        numbers = {int(item.strip()) for item in value.split(",")}
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Use comma-separated integers, e.g. 1,2."
        )

    if not numbers or any(number < 1 for number in numbers):
        raise argparse.ArgumentTypeError("Numbers must be positive.")

    return numbers


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all available VR test sessions.",
    )
    parser.add_argument(
        "--mouse",
        type=parse_selection,
        help="Comma-separated mouse numbers, e.g. 1,2",
    )
    parser.add_argument(
        "--day",
        type=parse_selection,
        help="Comma-separated day numbers, e.g. 1,2",
    )
    parser.add_argument(
        "--sorting-methods",
        nargs="+",
        choices=list(SORTERS),
        required=True,
    )
    parser.add_argument(
        "--bin-size",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--smooth-sigma",
        type=float,
        default=1.0,
    )

    args = parser.parse_args()
    
    # allow multiple sorting methods
    methods = list(dict.fromkeys(args.sorting_methods))

    if "ramps" in methods and not local_ramps_classification_csv_path.is_file():
        parser.error(
            f"Ramp classification CSV does not exist: {local_ramps_classification_csv_path},"
            " cannot sort units by their ramping activity in test block 0. "
        )
    
    # search nwb files
    if args.all:
        paths = sorted(local_nwb_path.glob("M*/D*/VR/*_typ-VR_beh.nwb"))
    else:
        paths = [
            local_nwb_path / f"M{mouse:02d}" / f"D{day:02d}" / "VR"
            / f"sub-M{mouse:02d}_ses-D{day:02d}_typ-VR_beh.nwb"
            for mouse in sorted(args.mouse)
            for day in sorted(args.day)
        ]

    selected = {}

    for path in paths:
        if not path.is_file():
            print(f"Skipping missing file: {path}", flush=True)
            continue

        mouse = int(path.parents[2].name[1:])
        day = int(path.parents[1].name[1:])
        selected[(mouse, day)] = path

    if not selected:
        parser.error("No matching NWB files found.")

    for (mouse_number, day_number), nwb_path in sorted(selected.items()):
        mouse = f"M{mouse_number:02d}"
        day = f"D{day_number:02d}"
        try:
            with NWBHDF5IO(
                str(nwb_path),
                mode="r",
                load_namespaces=True,
            ) as io:
                nwbfile = nap.NWBFile(io.read())
                
                stationary_interval = nwbfile['stationary']
                reward_intervals = label_trials(nwbfile)
                
                for sorting_method in methods:
                    try:
                        kwargs = {
                            'bin_size': args.bin_size,
                            'smooth_sigma': args.smooth_sigma,
                        }
                        if sorting_method == "ramps":
                            kwargs['ramps_csv'] = local_ramps_classification_csv_path
                        
                        sorted_activity, times, test_blocks = SORTERS[sorting_method](
                            nwbfile, 
                            **kwargs,
                        )

                        output_dir = local_project / 'analysis' / 'units' / mouse / day
                        output_dir.mkdir(parents=True, exist_ok=True)
                        output = (
                            output_dir
                            / f'{mouse}_{day}_VR_heatmap_sorted-by-{sorting_method}.png'
                        )

                        plot_heatmap(
                            sorted_activity,
                            times,
                            test_blocks,
                            reward_intervals,
                            output,
                            sorting_method,
                            stationary_interval,
                        )
                        print(f"Saved: {output}", flush=True)
                    
                    except Exception as e:
                        print(
                            f"Error processing {mouse} {day} with sorting method {sorting_method}: {e}",
                            flush=True,
                        )   
        except Exception as e:
            print(
                f"Error processing {mouse} {day}: {e}",
                flush=True,
            ) 



if __name__ == "__main__":
    main()
