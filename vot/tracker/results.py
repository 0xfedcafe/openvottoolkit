"""Results module for storing and retrieving tracker results."""

import os
import fnmatch
import glob
from collections.abc import Iterator
from typing import IO, Any, NamedTuple, TYPE_CHECKING, overload
from copy import copy
from vot import ToolkitException
from vot.region import Region, Special, SpecialCode, calculate_overlap, is_special
from vot.region.io import write_trajectory, read_trajectory
from vot.utilities import to_string

if TYPE_CHECKING:
    from vot.workspace.storage import Storage


class UnreadableResults(ToolkitException):
    """A stored result that cannot be read, such as a file cut short when a run was interrupted."""


class Results(object):
    """Generic results interface for storing and retrieving results."""

    def __init__(self, storage: "Storage") -> None:
        """Creates a new results interface.

        :param storage: Storage interface
        """
        self._storage = storage

    def exists(self, name: str) -> bool:
        """Returns true if the given file exists in the results storage.

        :param name: File name
        :type name: str

        :returns: True if the file exists
        :rtype: bool"""
        return self._storage.isdocument(name)

    def read(self, name: str) -> IO[Any] | None:
        """Returns a file handle for reading the given file from the results storage.

        :param name: File name
        :type name: str

        :returns: File handle
        :rtype: file"""
        if name.endswith(".bin"):
            return self._storage.read(name, binary=True)
        return self._storage.read(name)

    def write(self, name: str) -> IO[Any]:
        """Returns a file handle for writing the given file to the results storage.

        :param name: File name
        :type name: str

        :returns: File handle
        :rtype: file"""
        if name.endswith(".bin"):
            return self._storage.write(name, binary=True)
        return self._storage.write(name)

    def delete(self, name: str) -> bool:
        """Deletes the given file from the results storage.

        :param name: File name

        :returns: True if the file was deleted"""
        return self._storage.delete(name)

    def find(self, pattern: str) -> list[str]:
        """Returns a list of files matching the given pattern in the results storage.

        :param pattern: Pattern
        :type pattern: str

        :returns: List of files
        :rtype: list"""

        return fnmatch.filter(self._storage.documents(), pattern)

    def property_files(self, name: str) -> list[str]:
        """Returns the property files (``<name>_<property>.value``) of a trajectory.

        :param name: Trajectory name (without extension), taken literally even if it
            holds pattern characters such as ``[``."""
        return self.find(glob.escape(name) + "_*.value")
    
class Run(NamedTuple):
    """A stretch of a trajectory in which the tracker ran without being started again."""

    start: int
    """Frame of the initialization, or of a failure or crash that no run led to."""

    end: int
    """Frame that ended the run (not part of it), or the length of the trajectory."""

    failed: bool
    """Whether a failure or a crash ended the run."""


def property_name(name: str, propertyfile: str) -> str:
    """The property stored in ``<name>_<property>.value``."""
    return os.path.splitext(os.path.basename(propertyfile))[0][len(name) + 1:]


class Trajectory(object):
    """Trajectory class for storing and retrieving tracker trajectories."""

    @classmethod
    def exists(cls, results: Results, name: str) -> bool:
        """Returns true if the trajectory exists in the results storage.

        :param results: Results storage
        :type results: Results
        :param name: Trajectory name (without extension)
        :type name: str

        :returns: True if the trajectory exists
        :rtype: bool"""
        return results.exists(name + ".bin") or results.exists(name + ".txt")

    @classmethod
    def gather(cls, results: Results, name: str) -> list[str]:
        """Returns a list of files that are part of the trajectory.

        :param results: Results storage
        :type results: Results
        :param name: Trajectory name (without extension)
        :type name: str

        :returns: List of files
        :rtype: list"""

        # The same file that read() takes: the text one first.
        if results.exists(name + ".txt"):
            files = [name + ".txt"]
        elif results.exists(name + ".bin"):
            files = [name + ".bin"]
        else:
            return []

        for propertyfile in results.property_files(name):
            files.append(propertyfile)

        return files

    @classmethod
    def read(cls, results: Results, name: str) -> 'Trajectory':
        """Reads a trajectory from the results storage.

        :param results: Results storage
        :type results: Results
        :param name: Trajectory name (without extension)
        :type name: str

        :raises UnreadableResults: If the trajectory file cannot be read.
        :returns: Trajectory
        :rtype: Trajectory"""

        def parse_float(line: str) -> float | None:
            """Parses a float from a line.

            :param line: Line
            :type line: str

            :returns: Float value
            :rtype: float"""
            if not line.strip():
                return None
            return float(line.strip())

        def read_regions(filename: str) -> list[Region]:
            """Reads the regions of a trajectory file."""
            fp = results.read(filename)
            assert fp is not None, "read() returned None despite exists() returning True"
            try:
                with fp:
                    return read_trajectory(fp)
            except Exception as error:
                raise UnreadableResults("Result file {} cannot be read: {}".format(filename, error)) from error

        # The text file first, as the official toolkit reads it. A write removes the file
        # in the other format, so only older results can have both.
        if results.exists(name + ".txt"):
            regions = read_regions(name + ".txt")
        elif results.exists(name + ".bin"):
            regions = read_regions(name + ".bin")
        else:
            raise FileNotFoundError("Trajectory data not found: {}".format(name))

        trajectory = Trajectory(len(regions))
        trajectory._regions = regions

        for propertyfile in results.property_files(name):
            filehandle = results.read(propertyfile)
            assert filehandle is not None, "read() returned None despite find() reporting the file"
            with filehandle:
                propertyname = property_name(name, propertyfile)
                lines = list(filehandle.readlines())
                try:
                    trajectory._properties[propertyname] = [parse_float(line) for line in lines]
                except ValueError:
                    trajectory._properties[propertyname] = [line.strip() for line in lines]

        return trajectory

    def __init__(self, length: int) -> None:
        """Creates a new trajectory of the given length.

        :param length: Trajectory length
        :type length: int
        """
        # Typed as ``Region``: other subclasses are assigned later.
        self._regions: list[Region] = [Special(SpecialCode.UNKNOWN)] * length
        self._properties: dict[str, list[Any]] = dict()

    def set(self, frame: int, region: Region, properties: dict[str, Any] | None = None) -> None:
        """Sets the region for the given frame.

        :param frame: Frame index
        :param region: Region
        :param properties: Frame properties. Defaults to None.

        :raises IndexError: Frame index out of bounds"""
        if frame < 0 or frame >= len(self._regions):
            raise IndexError("Frame index out of bounds")

        self._regions[frame] = region

        if properties is None:
            properties = dict()

        for k, v in properties.items():
            if k not in self._properties:
                self._properties[k] = [None] * len(self._regions)
            self._properties[k][frame] = v

    def region(self, frame: int) -> Region:
        """Returns the region for the given frame.

        :param frame: Frame index

        :raises IndexError: Frame index out of bounds
        :returns: Region"""
        if frame < 0 or frame >= len(self._regions):
            raise IndexError("Frame index out of bounds")
        return self._regions[frame]

    def regions(self) -> list[Region]:
        """Returns the list of regions."""
        return copy(self._regions)

    def markers(self) -> tuple[list[int], list[int], list[int]]:
        """Returns the ascending frame indices of every INITIALIZATION, FAILURE and
        CRASH marker as ``(init, failure, crash)``.

        Both FAILURE and CRASH end a tracking run. For the robustness and crash counts use
        :meth:`failures` / :meth:`crashes`, which pair markers with runs.

        :returns: ``(init_idxs, failure_idxs, crash_idxs)``."""
        init_idxs: list[int] = []
        failure_idxs: list[int] = []
        crash_idxs: list[int] = []
        for i, region in enumerate(self._regions):
            if is_special(region, SpecialCode.INITIALIZATION):
                init_idxs.append(i)
            elif is_special(region, SpecialCode.FAILURE):
                failure_idxs.append(i)
            elif is_special(region, SpecialCode.CRASH):
                crash_idxs.append(i)
        return init_idxs, failure_idxs, crash_idxs

    def runs(self) -> list[Run]:
        """Splits the trajectory into runs, as the expected average overlap needs them.

        Every INITIALIZATION starts a run. The run ends at the next FAILURE or CRASH
        that has not ended an earlier run, and has then failed. Otherwise it lasts to
        the end of the trajectory and has not failed.

        A FAILURE or CRASH that ends no run (the tracker did not start) is a failed run
        of one frame. A trajectory without any marker is one failed run over all frames.

        :returns: The runs, in the order of their initializations."""
        starts, failure_idxs, crash_idxs = self.markers()
        ends = sorted(failure_idxs + crash_idxs)

        if not starts and not ends:
            return [Run(0, len(self), True)]

        runs: list[Run] = []
        taken = 0   # ends that have a run already

        for start in starts:
            while taken < len(ends) and ends[taken] < start:
                runs.append(Run(ends[taken], ends[taken] + 1, True))
                taken += 1

            if taken < len(ends):
                runs.append(Run(start, ends[taken], True))
                taken += 1
            else:
                runs.append(Run(start, len(self), False))

        runs.extend(Run(end, end + 1, True) for end in ends[taken:])
        return runs

    def failures(self) -> list[int]:
        """Returns the frame indices of counted tracking failures.

        A counted failure is a FAILURE marker that terminates an open run, i.e. one
        preceded by an INITIALIZATION not already paired with an earlier failure, so
        ``len(trajectory.failures())`` is the VOT robustness count. A CRASH does not
        close a run here; crashes are reported separately by :meth:`crashes`.

        :returns: Ascending frame indices of the counted tracking failures."""
        frames: list[int] = []
        in_run = False
        for i, region in enumerate(self._regions):
            if is_special(region, SpecialCode.INITIALIZATION):
                in_run = True
            elif is_special(region, SpecialCode.FAILURE) and in_run:
                frames.append(i)
                in_run = False
        return frames

    def crashes(self) -> list[int]:
        """Returns the frame indices of every CRASH marker.

        A crash is written when the runtime raises a tracker exception (a process
        crash or timeout) during initialize or update. Orphan crashes during a reinit
        attempt count too — the tracker failed to produce output in either case.

        :returns: Ascending frame indices of the CRASH markers."""
        return [i for i, region in enumerate(self._regions) if is_special(region, SpecialCode.CRASH)]

    @overload
    def properties(self, frame: None = ...) -> tuple[str, ...]: ...
    @overload
    def properties(self, frame: int) -> dict[str, Any]: ...
    def properties(self, frame: int | None = None) -> tuple[str, ...] | dict[str, Any]:
        """Returns the properties for the given frame, or a tuple of property names
        when ``frame`` is ``None``.

        :param frame: Frame index. Defaults to None.

        :raises IndexError: Frame index out of bounds
        :returns: Properties dict for a frame, or tuple of property names."""

        if frame is None:
            return tuple(self._properties.keys())

        if frame < 0 or frame >= len(self._regions):
            raise IndexError("Frame index out of bounds")

        return {k: v[frame] for k, v in self._properties.items() if v[frame] is not None}

    def confidences(self) -> list[float]:
        """Returns the confidence the tracker reported in every frame; 0 where it
        reported none."""
        return [self.properties(frame).get("confidence", 0) for frame in range(len(self))]

    def __len__(self) -> int:
        """Returns the length of the trajectory.

        :returns: Length
        :rtype: int"""
        return len(self._regions)
    
    def __iter__(self) -> Iterator[Region]:
        """Returns an iterator over the regions.

        :returns: Iterator
        :rtype: Iterator"""
        return iter(self._regions)

    def write(self, results: Results, name: str) -> None:
        """Writes the trajectory to the results storage.

        :param results: Results storage
        :type results: Results
        :param name: Trajectory name (without extension)
        :type name: str
        """
        from vot import config

        if config.results_binary:
            with results.write(name + ".bin") as fp:
                write_trajectory(fp, self._regions)
            other = name + ".txt"
        else:
            with results.write(name + ".txt") as fp:
                # write_trajectory_file(fp, self._regions)
                write_trajectory(fp, self._regions)
            other = name + ".bin"

        # A file in the other format, from a run with the other setting, could be read
        # instead of this one; so could the properties this run does not have.
        if results.exists(other):
            results.delete(other)

        for propertyfile in results.property_files(name):
            if property_name(name, propertyfile) not in self._properties:
                results.delete(propertyfile)

        for k, v in self._properties.items():
            with results.write(name + "_" + k + ".value") as fp:
                fp.writelines([to_string(e) + "\n" for e in v])


    def equals(self, trajectory: 'Trajectory', check_properties: bool = False, overlap_threshold: float = 0.99999) -> bool:
        """Returns true if the trajectories are equal.

        :param trajectory: The other trajectory to compare against.
        :type trajectory: Trajectory
        :param check_properties: Also require per-frame properties to match. Defaults to False.
        :type check_properties: bool, optional
        :param overlap_threshold: Minimum per-region overlap to treat two regions as equal. Defaults to 0.99999.
        :type overlap_threshold: float, optional

        :returns: True if the trajectories are equal, False otherwise.
        :rtype: bool"""
        if not len(self) == len(trajectory):
            return False

        for r1, r2 in zip(self.regions(), trajectory.regions()):
            if calculate_overlap(r1, r2) < overlap_threshold and not (is_special(r1) and is_special(r2)):
                return False

        if check_properties:
            if not set(self._properties.keys()) == set(trajectory._properties.keys()):
                return False
            for name, _ in self._properties.items():
                for p1, p2 in zip(self._properties[name], trajectory._properties[name]):
                    if not p1 == p2 and not (p1 is None and p2 is None):
                        return False
        return True
