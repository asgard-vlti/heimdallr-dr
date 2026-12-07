import numpy as np
import pathlib
import datetime
import warnings
import bisect
from dataclasses import replace
import tqdm.auto as tqdm
from ._fits import inspect_cube, read_cube_batches


class DataBundler:
    def __init__(self, base_path):
        """Create a data bundler rooted at a base directory.

        Parameters
        ----------
        base_path : str or pathlib.Path
            Either a root directory containing YYYYMMDD folders or a single
            YYYYMMDD folder.
        """
        self.base_path = pathlib.Path(base_path)

    def _coerce_utc_naive(self, value):
        """Convert datetimes to naive UTC for internal comparisons."""
        if value.tzinfo is None:
            return value
        return value.astimezone(datetime.timezone.utc).replace(tzinfo=None)

    def _extract_camera_settings(self, header):
        """Extract camera settings used to check consistency across files.

        Parameters
        ----------
        header : astropy.io.fits.Header
            FITS header to inspect.

        Returns
        -------
        dict
            Mapping with keys ``fps``, ``readout_mode``, and ``camera_gain``.
            Values are ``None`` when no matching header keyword is present.
        """

        def _first_present(keys):
            for key in keys:
                if key in header:
                    return header[key]
            return None

        return {
            "fps": _first_present(("FPS", "FRAMERATE", "FRAME_RATE")),
            "readout_mode": _first_present(
                ("RO_MODE", "READMODE", "READOUT", "READOUT_MODE", "RDOUTMOD")
            ),
            "camera_gain": _first_present(("GAIN", "CAMGAIN", "CAM_GAIN")),
        }

    def _warn_if_camera_settings_changed(self, settings_by_file):
        """Warn if fps/readout mode/gain change across selected files.

        Parameters
        ----------
        settings_by_file : list[tuple[datetime.datetime, dict]]
            Per-file camera settings keyed by cube start time.
        """
        if not settings_by_file:
            return

        unique_values = {
            "fps": set(),
            "readout_mode": set(),
            "camera_gain": set(),
        }
        for _, settings in settings_by_file:
            for key in unique_values:
                unique_values[key].add(settings.get(key))

        changed = {
            k: sorted(v, key=lambda x: str(x))
            for k, v in unique_values.items()
            if len(v) > 1
        }
        if not changed:
            return

        first_file = settings_by_file[0][0]
        last_file = settings_by_file[-1][0]
        warnings.warn(
            "Camera settings changed within requested time range "
            f"({first_file} -> {last_file}): {changed}",
            RuntimeWarning,
            stacklevel=2,
        )

    def _cube_overlap_slice(
        self,
        cube_start: datetime.datetime,
        n_frames: int,
        fps: float,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ):
        """Compute frame-index overlap of a cube with a requested time window.

        Parameters
        ----------
        cube_start : datetime.datetime
            Timestamp of the first frame in the cube.
        n_frames : int
            Number of frames in the cube.
        fps : float
            Frame rate in frames per second.
        start_time : datetime.datetime
            Requested start time.
        end_time : datetime.datetime
            Requested end time.

        Returns
        -------
        tuple[int, int] or None
            Frame slice ``(start_idx, end_idx)`` with ``end_idx`` exclusive,
            or ``None`` when there is no overlap.
        """
        cube_duration = datetime.timedelta(seconds=n_frames / fps)
        cube_end = cube_start + cube_duration

        overlap_start = max(start_time, cube_start)
        overlap_end = min(end_time, cube_end)
        if overlap_start >= overlap_end:
            return None

        start_offset_s = (overlap_start - cube_start).total_seconds()
        end_offset_s = (overlap_end - cube_start).total_seconds()

        start_idx = int(np.floor(start_offset_s * fps))
        end_idx = int(np.ceil(end_offset_s * fps))

        start_idx = max(0, min(start_idx, n_frames))
        end_idx = max(0, min(end_idx, n_frames))
        if end_idx <= start_idx:
            return None

        return start_idx, end_idx

    def _iter_relevant_date_dirs(self, root, start_time, end_time):
        """Yield existing YYYYMMDD folders relevant to a time window.

        Includes one day prior to ``start_time`` to catch cubes that start
        before midnight but overlap the requested interval.
        """
        day = start_time.date() - datetime.timedelta(days=1)
        end_day = end_time.date()
        while day <= end_day:
            day_dir = root / day.strftime("%Y%m%d")
            if day_dir.is_dir():
                yield day, day_dir
            day += datetime.timedelta(days=1)

    def _validate_time_range(self, start_time, end_time):
        """Validate that ``start_time`` and ``end_time`` define a non-empty range."""
        start_time = self._coerce_utc_naive(start_time)
        end_time = self._coerce_utc_naive(end_time)
        if end_time <= start_time:
            raise ValueError("end_time must be after start_time.")

    def _resolve_root(self):
        """Resolve the search root from ``self.base_path``."""
        pth = self.base_path
        if pth.name.isdigit() and len(pth.name) == 8:
            return pth.parent
        return pth

    def _iter_candidate_files(self, crop, start_time, end_time, *, timestamp="start"):
        """Yield candidate files likely to overlap the requested range.

        Parameters
        ----------
        crop : str
            Camera/crop prefix in filenames.
        start_time : datetime.datetime
            Requested start time.
        end_time : datetime.datetime
            Requested end time.

        Yields
        ------
        tuple[datetime.datetime, pathlib.Path]
            Parsed file start time and file path.

        Notes
        -----
        This narrows work by only yielding files whose starts are inside the
        requested interval plus one predecessor file per day. For completion
        timestamps, include the next save and search across midnight.
        """
        root = self._resolve_root()
        pth = self.base_path
        start_time = self._coerce_utc_naive(start_time)
        end_time = self._coerce_utc_naive(end_time)

        last_day = end_time + datetime.timedelta(days=1) if timestamp == "completed" else end_time
        relevant_dirs = list(self._iter_relevant_date_dirs(root, start_time, last_day))
        if not relevant_dirs and pth.is_dir():
            relevant_dirs = [(start_time.date(), pth)]

        for day, date_dir in relevant_dirs:
            file_entries = []
            for file in sorted(date_dir.glob(f"{crop}_T*.fits")):
                try:
                    time_str = file.stem.split("_T", 1)[1]
                    time_of_day = datetime.datetime.strptime(
                        time_str, "%H_%M_%S.%f"
                    ).time()
                except (IndexError, ValueError):
                    continue

                file_time = datetime.datetime.combine(day, time_of_day)
                file_entries.append((file_time, file))

            if not file_entries:
                continue

            file_times = [t for t, _ in file_entries]
            left = max(0, bisect.bisect_left(file_times, start_time) - 1)
            right = bisect.bisect_right(file_times, end_time)

            if timestamp == "completed":
                # The next completion may contain the final requested frames.
                left = bisect.bisect_right(file_times, start_time)
                right += 1

            for file_time, file in file_entries[left:right]:
                yield file_time, file

    def _frame_times_for_slice(self, file_time, start_idx, end_idx, fps):
        """Build per-frame timestamps for a slice in ``datetime64[us]`` format."""
        start_us = np.datetime64(file_time, "us")
        frame_idx = np.arange(start_idx, end_idx, dtype=np.float64)
        dt_us = np.rint((frame_idx / fps) * 1e6).astype(np.int64)
        return start_us + dt_us.astype("timedelta64[us]")

    def _build_overlap_plan(self, crop, start_time, end_time, *, timestamp="start"):
        """Build an overlap plan shared by loading and reduction methods.

        Returns
        -------
        overlap_plan : list[tuple]
            Selected cubes sorted by their first frame time.
        settings_by_file : list[tuple[datetime.datetime, dict]]
            Camera settings for files that contribute overlap, keyed by cube
            start time.
        """
        overlap_plan = []
        settings_by_file = []

        start_time = self._coerce_utc_naive(start_time)
        end_time = self._coerce_utc_naive(end_time)

        if timestamp not in ("start", "completed"):
            raise ValueError("timestamp must be 'start' or 'completed'")
        for file_time, file in self._iter_candidate_files(
            crop, start_time, end_time, timestamp=timestamp
        ):
            try:
                cube = inspect_cube(file, filename_time=file_time, timestamp=timestamp,
                                    start=start_time, end=end_time)
                settings = self._extract_camera_settings(cube.header)
                if timestamp == "completed":
                    if cube.first >= cube.stop:
                        continue
                    file_time = cube.cube_start.astype("datetime64[us]").item()
                else:
                    overlap = self._cube_overlap_slice(
                        cube_start=file_time, n_frames=cube.shape[0], fps=cube.fps,
                        start_time=start_time, end_time=end_time,
                    )
                    if overlap is None:
                        continue
                    cube = replace(cube, first=overlap[0], stop=overlap[1])
                settings_by_file.append((file_time, settings))
                overlap_plan.append(cube)
            except Exception as e:
                print(f"Error loading {file}: {e}")

        overlap_plan.sort(key=lambda cube: cube.cube_start)
        return overlap_plan, settings_by_file

    def load_between(
        self, crop: str, start_time: datetime.datetime, end_time: datetime.datetime
    ):
        """Load data between two datetimes.

        TODO: check what % of the requested time range is actually covered by returned frames
        and provide this as feedback to the user.

        Returns
        -------
        times_used : list[datetime.datetime]
            Start times of cubes that contributed frames.
        frames : np.ndarray
            Concatenated frame stack of shape (n_frames, ny, nx).
        frame_times : np.ndarray
            Per-frame timestamps as ``datetime64[us]`` aligned 1:1 with
            ``frames``.
        """
        self._validate_time_range(start_time, end_time)

        start_time = self._coerce_utc_naive(start_time)
        end_time = self._coerce_utc_naive(end_time)

        overlap_plan, settings_by_file = self._build_overlap_plan(
            crop, start_time, end_time
        )

        if not overlap_plan:
            raise ValueError("No files found in requested range.")

        selected = []
        times_used = []

        for cube in tqdm.tqdm(
            overlap_plan, desc="Loading frames"
        ):
            try:
                file_time = cube.cube_start.astype("datetime64[us]").item()
                frame_slice = np.concatenate([
                    frames for _, frames in read_cube_batches(cube)
                ])
                frame_times_slice = self._frame_times_for_slice(
                    file_time, cube.first, cube.stop, cube.fps
                )
                times_used.append(file_time)
                selected.append((file_time, frame_slice, frame_times_slice))
            except Exception as e:
                print(f"Error loading {cube.path}: {e}")

        if not selected:
            raise ValueError("No frames found in requested range.")

        self._warn_if_camera_settings_changed(settings_by_file)

        selected.sort(key=lambda x: x[0])
        times_used.sort()
        frames = np.concatenate([frame for _, frame, _ in selected])
        frame_times = np.concatenate([times for _, _, times in selected])
        return times_used, frame_times, frames

    def apply_fn_to_frames(
        self, crop: str, start_time: datetime.datetime, end_time: datetime.datetime, fn,
        *, timestamp="start", batch_size=256, vectorized=False,
    ):
        """Apply a per-frame function over a time range without storing full frames.

        Set timestamp='completed' for filenames marking the end of a cube.
        In that mode frame times select [start_time, end_time). batch_size limits
        the number of frames loaded together for evaluation. With vectorized=True,
        fn receives an array of shape (n, ny, nx) and must return an array of
        shape (n, ...), with one result per input frame in the same order.
        For example, use ``lambda frames: frames.max(axis=(1, 2))`` for peaks.

        For 30GB RAM and Heimdallr/Baldr crop sizes this is needed for processing
        longer than 1hr at 1000Hz (otherwise you can fit the images).

        # TODO: make this also accept time dependent functions fn(frame, time)

        This performs two passes:
        1) Scan relevant files, validate headers, and build an overlap plan.
        2) Read the planned slices and store the callback outputs.

        Returns
        -------
        times_used : list[datetime.datetime]
            Start times of cubes that contributed processed outputs.
        frame_times : np.ndarray
            UTC timestamps aligned with results (nanoseconds for completed cubes,
            microseconds for start timestamps).
        results : np.ndarray
            Concatenated function outputs. Shape is ``(n_frames, ...)``.
        """
        self._validate_time_range(start_time, end_time)

        start_time = self._coerce_utc_naive(start_time)
        end_time = self._coerce_utc_naive(end_time)

        overlap_plan, settings_by_file = self._build_overlap_plan(
            crop, start_time, end_time, timestamp=timestamp
        )
        if not overlap_plan:
            raise ValueError("No files found in requested range.")

        self._warn_if_camera_settings_changed(settings_by_file)

        # Pass 2: apply fn per frame and keep only computed outputs.
        times_used = []
        frame_times_chunks = []
        results_chunks = []

        for cube in tqdm.tqdm(
            overlap_plan, desc="Processing frames"
        ):
            try:
                file_time = cube.cube_start.astype("datetime64[us]").item()
                outputs = []
                for _, frames in read_cube_batches(cube, batch_size=batch_size):
                    if vectorized:
                        values = np.asarray(fn(frames))
                        if values.ndim == 0 or values.shape[0] != len(frames):
                            raise ValueError("Vectorized fn must return one result per frame")
                        outputs.append(values)
                    else:
                        outputs.extend(np.asarray(fn(frame)) for frame in frames)
                out_chunk = np.concatenate(outputs) if vectorized else np.stack(outputs)
                frame_times_chunk = (
                    cube.times() if timestamp == "completed" else
                    self._frame_times_for_slice(file_time, cube.first, cube.stop, cube.fps)
                )
                times_used.append(file_time)
                frame_times_chunks.append(frame_times_chunk)
                results_chunks.append(out_chunk)
            except Exception as e:
                if vectorized:
                    raise
                print(f"Error applying function to {cube.path}: {e}")

        if not results_chunks:
            raise ValueError("No frame results produced in requested range.")

        frame_times = np.concatenate(frame_times_chunks)
        results = np.concatenate(results_chunks)
        return times_used, frame_times, results

    def load_camera_settings(
        self, start_time: datetime.datetime, end_time: datetime.datetime
    ):
        """Load camera settings for files overlapping a time range.

        Returns
        -------
        settings_by_file : list[tuple[datetime.datetime, dict]]
            Camera settings for files that overlap the requested range,
            keyed by cube start time.
        """
        start_time = self._coerce_utc_naive(start_time)
        end_time = self._coerce_utc_naive(end_time)

        _, settings_by_file = self._build_overlap_plan(
            crop="baldr1",  # note that crop is irrelevant here since all crops share the same camera
            start_time=start_time,
            end_time=end_time,
        )
        return settings_by_file
