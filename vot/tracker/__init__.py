"""This module contains the base classes for trackers and the registry of known
trackers."""

from __future__ import annotations

import os
import re
import configparser
import copy
from types import TracebackType
from numbers import Real
from typing import Iterable, Callable, Any, TYPE_CHECKING
from collections import OrderedDict
from abc import abstractmethod, ABC

import yaml
from typing_extensions import Self

from vot import ToolkitException
from vot.dataset import Frame
from vot.utilities import to_string
from vot.region import Region, Special, SpecialCode

if TYPE_CHECKING:
    from vot.workspace.storage import Storage

class TrackerException(ToolkitException):
    """Base class for all tracker related exceptions."""

    def __init__(self, *args: object, tracker: "Tracker", tracker_log: str | None = None) -> None:
        """Initialize the exception.

        :param tracker: Tracker that caused the exception.
        :param tracker_log: Optional log message. Defaults to None.
        """
        super().__init__(*args)
        self._tracker_log: str | None = tracker_log
        self._tracker: "Tracker" = tracker
        #: Statuses and times of the frames answered before the error, if raised from a full run.
        self.partial: "RunResult | None" = None

    @property
    def log(self) -> str | None:
        """Returns the log message of the tracker, or ``None`` if none was captured."""
        return self._tracker_log

    @property
    def tracker(self) -> "Tracker":
        """Returns the tracker that caused the exception."""
        return self._tracker

class TrackerTimeoutException(TrackerException):
    """Exception raised when the tracker communication times out."""
    pass

VALID_IDENTIFIER = re.compile("^[a-zA-Z0-9-_]+$")

VALID_REFERENCE = re.compile("^([a-zA-Z0-9-_]+)(@[a-zA-Z0-9-_]*)?$")

def is_valid_identifier(identifier: str) -> bool:
    """Checks if the identifier is valid.

    :param identifier: The identifier to check.
    :type identifier: str

    :returns: True if the identifier is valid, False otherwise.
    :rtype: bool"""
    return not VALID_IDENTIFIER.match(identifier) is None

def is_valid_reference(reference: str) -> bool:
    """Checks if the reference is valid.

    :param reference: The reference to check.
    :type reference: str

    :returns: True if the reference is valid, False otherwise.
    :rtype: bool"""
    return not VALID_REFERENCE.match(reference) is None

def parse_reference(reference: str) -> tuple[str | None, str | None]:
    """Parses the reference into identifier and version.

    :param reference: The reference to parse.
    :type reference: str

    :returns: A tuple containing the identifier and the version.
    :rtype: tuple
    :raises ValueError: If the reference is not valid."""
    matches = VALID_REFERENCE.match(reference)
    if not matches:
        return None, None
    return matches.group(1), matches.group(2)[1:] if not matches.group(2) is None else None

_runtime_protocols: dict[str, Callable[..., "TrackerRuntime"]] = {}

def register_runtime_protocol(protocol: str, constructor: Callable[..., "TrackerRuntime"]) -> None:
    """Registers a runtime protocol with the given constructor.

    :param protocol: The name of the protocol.
    :type protocol: str
    :param constructor: The constructor for the runtime protocol.
    :type constructor: callable
    """
    if protocol in _runtime_protocols:
        raise ValueError("Runtime protocol '{}' is already registered".format(protocol))

    _runtime_protocols[protocol] = constructor

class Registry(object):
    """Repository of known trackers.

    Trackers are loaded from manifest files in one or more directories.
    """

    def __init__(self, directories: Iterable[str], root: str | None = None) -> None:
        """Initialize the registry.

        :param directories: List of directories to scan for trackers.
        :type directories: list
        :param root: The root directory of the workspace. Defaults to the current working directory.
        :type root: str | None, optional
        """
        if root is None:
            root = os.getcwd()

        from vot import get_logger

        logger = get_logger()

        trackers: dict[str, Tracker] = dict()
        registries: list[str] = []
        #: The registry paths as the workspace lists them, kept to dump them back.
        self.workspace_paths: list[str] = []

        for directory in directories:
            if not os.path.isabs(directory):
                directory = os.path.normpath(os.path.abspath(os.path.join(root, directory)))

            if os.path.isdir(directory):
                registries.append(os.path.join(directory, "trackers.yaml"))
                registries.append(os.path.join(directory, "trackers.ini"))

            if os.path.isfile(directory):
                registries.append(directory)

        for registry in list(dict.fromkeys(registries)):
            if not os.path.isfile(registry):
                continue

            logger.debug("Scanning registry %s", registry)

            extension = os.path.splitext(registry)[1].lower()

            if extension == ".yaml":
                with open(registry, 'r') as fp:
                    metadata = yaml.load(fp, Loader=yaml.BaseLoader)
                for k, v in metadata.items():
                    if not is_valid_identifier(k):
                        logger.warning("Invalid tracker identifier %s in %s", k, registry)
                        continue
                    if k in trackers:
                        logger.warning("Duplicate tracker identifier %s in %s", k, registry)
                        continue

                    trackers[k] = Tracker(_identifier=k, _source=registry, **v)

            if extension == ".ini":
                config = configparser.ConfigParser()
                config.read(registry)
                for section in config.sections():
                    if not is_valid_identifier(section):
                        logger.warning("Invalid identifier %s in %s", section, registry)
                        continue
                    if section in trackers:
                        logger.warning("Duplicate tracker identifier %s in %s", section, registry)
                        continue

                    trackers[section] = Tracker(_identifier=section, _source=registry, **config[section])

        self._trackers = OrderedDict(sorted(trackers.items(), key=lambda t: t[0]))
        logger.debug("Found %d trackers", len(self._trackers))

    def __getitem__(self, reference: str) -> "Tracker":
        """Returns the tracker for the given reference."""

        return self.resolve(reference, skip_unknown=False, resolve_plural=False)[0]

    def __contains__(self, reference: str) -> bool:
        """Checks if the tracker is registered."""
        identifier, _ = parse_reference(reference)
        return identifier in self._trackers

    def __iter__(self) -> Iterable["Tracker"]:
        """Returns an iterator over the trackers."""
        return iter(self._trackers.values())

    def __len__(self) -> int:
        """Returns the number of trackers."""
        return len(self._trackers)

    def resolve(
        self,
        *references: str,
        storage: Storage | None = None,
        skip_unknown: bool = True,
        resolve_plural: bool = True,
    ) -> list["Tracker"]:
        """Resolves the references to trackers.

        :param storage: Storage to use for resolving references. ``None`` means
            no per-version resolution.
        :param skip_unknown: Skip unknown trackers.
        :param resolve_plural: Resolve plural references.

        :raises ToolkitException: When a reference cannot be resolved and ``skip_unknown`` is not set.
        :returns: Resolved trackers."""

        trackers: list["Tracker"] = []

        for reference in references:

            if resolve_plural and reference.startswith("#"):
                tag = reference[1:]
                if not is_valid_identifier(tag):
                    continue
                for tracker in self._trackers.values():
                    if tracker.tagged(tag):
                        # Use the versions found in storage, or the base tracker when the
                        # tracker has not been evaluated yet (mirrors a plain identifier).
                        versions = self._find_versions(tracker.identifier, storage)
                        trackers.extend(versions if versions else [tracker.reversion(None)])
                continue

            identifier, version = parse_reference(reference)

            if identifier is None or identifier not in self._trackers:
                if not skip_unknown:
                    raise ToolkitException("Unable to resolve tracker reference: {}".format(reference))
                continue

            base = self._trackers[identifier]

            if version == "":
                trackers.extend(self._find_versions(identifier, storage))
            else:
                trackers.append(base.reversion(version))

        return trackers

    def _find_versions(self, identifier: str, storage: Storage | None) -> list["Tracker"]:
        """Finds all versions of the tracker in the storage.

        :param identifier: The identifier of the tracker.
        :param storage: The storage to use for finding the versions, or ``None``
            to skip per-version lookup.

        :returns: List of trackers."""

        trackers: list["Tracker"] = []

        if storage is None:
            return trackers

        for reference in storage.folders():
            if reference.startswith(identifier + "@") or reference == identifier:
                parsed_id, version = parse_reference(reference)
                if parsed_id is None or parsed_id not in self._trackers:
                    continue
                base = self._trackers[parsed_id]
                trackers.append(base.reversion(version))

        return trackers

    def references(self) -> list[str]:
        """Returns a list of all tracker references.

        :returns: List of tracker references.
        :rtype: list"""
        return [t.reference for t in self._trackers.values()]

    def identifiers(self) -> list[str]:
        """Returns a list of all tracker identifiers.

        :returns: List of tracker identifiers.
        :rtype: list"""
        return [t.identifier for t in self._trackers.values()]

class Tracker(object):
    """Tracker definition class."""

    @staticmethod
    def _collect_prefixed(
        prefix: str,
        bulk_key: str,
        kwargs: dict[str, Any],
        transform_key: Callable[[str], str] = str.lower,
        transform_value: Callable[[Any], Any] = lambda v: v,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Split ``kwargs`` into one collection and the rest.

        Entries arrive either as a bulk ``bulk_key`` dict (keys kept verbatim) or as
        individual ``prefix``-prefixed keys (stripped of the prefix and passed through
        ``transform_key``); all values pass through ``transform_value``.

        :returns: Tuple of the collection and the remaining keyword arguments.
        :rtype: tuple"""
        collected: dict[str, Any] = dict()
        other: dict[str, Any] = dict()

        if bulk_key in kwargs:
            if isinstance(kwargs[bulk_key], dict):
                collected.update({k: transform_value(v) for k, v in kwargs[bulk_key].items()})
            del kwargs[bulk_key]

        for name, value in kwargs.items():
            if name.startswith(prefix) and len(name) > len(prefix):
                collected[transform_key(name[len(prefix):])] = transform_value(value)
            else:
                other[name] = value

        return collected, other

    @staticmethod
    def _collect_envvars(**kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        """Collects environment variables from the keyword arguments.

        :returns: Tuple of environment variables and other keyword arguments.
        :rtype: tuple"""
        return Tracker._collect_prefixed("env_", "env", kwargs, str.upper, os.path.expandvars)

    @staticmethod
    def _collect_arguments(**kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        """Collects arguments from the keyword arguments.

        :returns: Tuple of arguments and other keyword arguments.
        :rtype: tuple"""
        return Tracker._collect_prefixed("arg_", "arguments", kwargs)

    @staticmethod
    def _collect_metadata(**kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        """Collects metadata from the keyword arguments.

        :returns: Tuple of metadata and other keyword arguments.
        :rtype: tuple
        Examples:
            >>> Tracker._collect_metadata(meta_author="John Doe", meta_year=2018)
            ({'author': 'John Doe', 'year': 2018}, {})
        """
        return Tracker._collect_prefixed("meta_", "metadata", kwargs)

    def __init__(self, _identifier: str, _source: str, command: str, protocol: str | None = None, label: str | None = None, version: str | None = None, tags: str | list[str] | None = None, storage: str | None = None, **kwargs: Any) -> None:
        """Initializes the tracker definition.

        :param _identifier: The identifier of the tracker.
        :type _identifier: str
        :param _source: The source of the tracker.
        :type _source: str
        :param command: The command to execute.
        :type command: str
        :param protocol: The protocol of the tracker. Defaults to None.
        :type protocol: str, optional
        :param label: The label of the tracker. Defaults to None.
        :type label: str, optional
        :param version: The version of the tracker. Defaults to None.
        :type version: str, optional
        :param tags: The tags of the tracker. Defaults to None.
        :type tags: str, optional
        :param storage: The storage of the tracker. Defaults to None.
        :type storage: str, optional
        :param **kwargs: Additional keyword arguments.

        :raises TrackerException: When the version is not a valid identifier."""
        from vot.workspace import LocalStorage
        self._identifier = _identifier
        self._source = _source
        self._command = command
        self._protocol = protocol
        self._storage = LocalStorage(storage) if storage is not None else None
        self._label = label if label is not None else _identifier
        self._version = to_string(version) if not version is None else None
        self._envvars, args = Tracker._collect_envvars(**kwargs)
        self._metadata, args = Tracker._collect_metadata(**args)
        self._arguments, self._args = Tracker._collect_arguments(**args)

        if tags is None:
            self._tags: list[str] = []
        elif isinstance(tags, str):
            self._tags = tags.split(",")
        else:
            self._tags = list(tags)
        self._tags = [tag.strip() for tag in self._tags]
        self._tags = [tag for tag in self._tags if is_valid_identifier(tag)]

        if not self._version is None and not is_valid_identifier(self._version):
            raise TrackerException("Illegal version format", tracker=self)

    def reversion(self, version: str | None = None) -> "Tracker":
        """Creates a new tracker instance for the specified version.

        :param version: New version, or None to return this instance unchanged.

        :returns: This instance if the version is unchanged, otherwise a shallow copy with the new version."""
        if self.version == version or version is None:
            return self
        tracker = copy.copy(self)
        tracker._version = version
        return tracker

    def runtime(self, log: bool = False) -> "TrackerRuntime":
        """Creates a new runtime instance for this tracker instance."""
        if not self._command:
            raise TrackerException("Tracker does not have an attached executable", tracker=self)

        if self._protocol is None:
            raise TrackerException("Tracker does not have an attached protocol and can not be executed", tracker=self)

        if not self._protocol in _runtime_protocols:
            raise TrackerException("Runtime protocol '{}' not available".format(self._protocol), tracker=self)

        return _runtime_protocols[self._protocol](self, self._command, log=log, envvars=self._envvars, arguments=self._arguments, **self._args)

    def __eq__(self, other: object) -> bool:
        """Checks if two trackers are equal.

        :param other: The other tracker.
        :type other: Tracker

        :returns: True if the trackers are equal, False otherwise.
        :rtype: bool"""
        if other is None or not isinstance(other, Tracker):
            return False

        return self.reference == other.reference

    def __hash__(self) -> int:
        """Returns the hash of the tracker."""
        return hash(self.reference)

    def __repr__(self) -> str:
        """Returns the string representation of the tracker."""
        return self.reference

    @property
    def source(self) -> str:
        """Returns the source of the tracker."""
        return self._source

    @property
    def storage(self) -> Storage | None:
        """Returns the storage of the tracker results, or ``None`` when the tracker
        was constructed without an associated workspace storage."""
        return self._storage

    @property
    def identifier(self) -> str:
        """Returns the identifier of the tracker."""
        return self._identifier

    @property
    def label(self) -> str:
        """Returns the label of the tracker. If the version is specified, the label will
        contain the version as well.

        :returns: Label of the tracker."""
        if self._version is None:
            return self._label
        return self._label + " (" + self._version + ")"

    @property
    def version(self) -> str | None:
        """Returns the version of the tracker, or ``None`` when no version is specified."""
        return self._version

    @property
    def reference(self) -> str:
        """Returns the reference of the tracker. If the version is specified, the
        reference will contain the version as well.

        :returns: Reference of the tracker."""
        if self._version is None:
            return self._identifier
        return self._identifier + "@" + self._version

    @property
    def protocol(self) -> str | None:
        """Returns the communication protocol used by this tracker, if any."""
        return self._protocol

    def describe(self) -> dict[str, Any]:
        """Returns a dictionary containing the tracker description.

        :returns: Dictionary containing the tracker description.
        :rtype: dict"""
        data = dict(command=self._command, label=self.label, protocol=self.protocol, arguments=self._arguments, env=self._envvars)
        data.update(self._args)
        return data

    def metadata(self, key: str) -> object | None:
        """Returns the metadata value for specified key."""
        if not key in self._metadata:
            return None
        return self._metadata[key]

    def tagged(self, tag: str) -> bool:
        """Returns true if the tracker is tagged with specified tag.

        :param tag: The tag to check.
        :type tag: str

        :returns: True if the tracker is tagged with specified tag, False otherwise.
        :rtype: bool"""
        for t in self._tags:
            if t == tag:
                return True
        return False

#: The properties a tracker reports for an object in a frame, by name. Their values have no
#: fixed type: a TraX tracker sends text, a Python tracker any object, and the stored results
#: read back as numbers, or as text where a value is not a number.
ObjectProperties = dict[str, Any]


class ObjectStatus(tuple[Region, ObjectProperties]):
    """Tuple-like immutable container for an object state."""

    __slots__ = ()
    _fields = ("region", "properties")

    def __new__(cls, region: Region, properties: ObjectProperties) -> "ObjectStatus":
        if not isinstance(region, Region):
            raise TypeError("ObjectStatus.region must be a Region")
        if not isinstance(properties, dict):
            raise TypeError("ObjectStatus.properties must be a dict")
        return super().__new__(cls, (region, properties))

    @property
    def region(self) -> Region:
        return self[0]

    @property
    def properties(self) -> ObjectProperties:
        return self[1]

    @classmethod
    def _make(cls, iterable: Iterable[Any]) -> "ObjectStatus":
        region, properties = iterable
        return cls(region, properties)

    def _asdict(self) -> OrderedDict[str, Any]:
        return OrderedDict(zip(self._fields, self))

    def _replace(self, **kwargs: Any) -> "ObjectStatus":
        return self.__class__(
            kwargs.get("region", self.region),
            kwargs.get("properties", self.properties)
        )


class ObjectQuery(tuple[Region, ObjectProperties, int]):
    """Tuple-like immutable container for an object query."""

    __slots__ = ()
    _fields = ("state", "properties", "offset")

    def __new__(cls, state: Region, properties: ObjectProperties, offset: int) -> "ObjectQuery":
        if not isinstance(state, Region):
            raise TypeError("ObjectQuery.state must be a Region")
        if not isinstance(properties, dict):
            raise TypeError("ObjectQuery.properties must be a dict")
        if not isinstance(offset, int):
            raise TypeError("ObjectQuery.offset must be an int")
        return super().__new__(cls, (state, properties, offset))

    @property
    def state(self) -> Region:
        return self[0]

    @property
    def properties(self) -> ObjectProperties:
        return self[1]

    @property
    def offset(self) -> int:
        return self[2]

    @classmethod
    def _make(cls, iterable: Iterable[Any]) -> "ObjectQuery":
        state, properties, offset = iterable
        return cls(state, properties, offset)

    def _asdict(self) -> OrderedDict[str, Any]:
        return OrderedDict(zip(self._fields, self))

    def _replace(self, **kwargs: Any) -> "ObjectQuery":
        return self.__class__(
            kwargs.get("state", self.state),
            kwargs.get("properties", self.properties),
            kwargs.get("offset", self.offset)
        )


# Objects passed to or returned from a tracker runtime: a list (multi-object) or a
# single ObjectStatus (single-object).
FrameObjects = list[ObjectStatus] | ObjectStatus


class FrameResult(tuple[FrameObjects, float]):
    """Tuple-like immutable container for per-frame tracker output."""

    __slots__ = ()
    _fields = ("objects", "time")

    def __new__(cls, objects: FrameObjects, time: float) -> "FrameResult":
        if not isinstance(time, Real):
            raise TypeError("FrameResult.time must be a real number")
        # Verify that objects is a list of ObjectStatus
        if not isinstance(objects, list):
            objects = [objects]
        if not all(isinstance(o, ObjectStatus) for o in objects):
            raise TypeError("FrameResult.objects must contain only ObjectStatus")
        
        return super().__new__(cls, (objects, float(time)))

    @property
    def objects(self) -> FrameObjects:
        return self[0]

    @property
    def time(self) -> float:
        return self[1]

    @classmethod
    def _make(cls, iterable: Iterable[Any]) -> "FrameResult":
        objects, time = iterable
        return cls(objects, time)

    def _asdict(self) -> OrderedDict[str, Any]:
        return OrderedDict(zip(self._fields, self))

    def _replace(self, **kwargs: Any) -> "FrameResult":
        return self.__class__(
            kwargs.get("objects", self.objects),
            kwargs.get("time", self.time)
        )


class RunResult(tuple[list[list[ObjectStatus]], list[float]]):
    """Tuple-like immutable container for full-run tracker output: the status of every
    query in every frame, indexed ``[query][frame]``, and the time of every frame."""

    __slots__ = ()
    _fields = ("objects", "times")

    def __new__(cls, objects: list[list[ObjectStatus]], times: list[float]) -> "RunResult":
        if not isinstance(objects, list):
            raise TypeError("RunResult.objects must be a list")
        if not isinstance(times, list):
            raise TypeError("RunResult.times must be a list")
        if not all(isinstance(t, Real) for t in times):
            raise TypeError("RunResult.times must contain only real numbers")
        return super().__new__(cls, (objects, [float(t) for t in times]))

    @property
    def objects(self) -> list[list[ObjectStatus]]:
        return self[0]

    @property
    def times(self) -> list[float]:
        return self[1]

    @classmethod
    def _make(cls, iterable: Iterable[Any]) -> "RunResult":
        objects, times = iterable
        return cls(objects, times)

    def _asdict(self) -> OrderedDict[str, Any]:
        return OrderedDict(zip(self._fields, self))

    def _replace(self, **kwargs: Any) -> "RunResult":
        return self.__class__(
            kwargs.get("objects", self.objects),
            kwargs.get("times", self.times)
        )


RunQueries = list[ObjectQuery]


class TrackerRuntime(ABC):
    """Base class for tracker runtime implementations.

    Tracker runtime is responsible for running the tracker executable and communicating
    with it.
    """

    def __init__(self, tracker: Tracker) -> None:
        """Creates a new tracker runtime instance.

        :param tracker: The tracker instance.
        :type tracker: Tracker
        """
        self._tracker = tracker

    def run(self, frames: Iterable[Frame], queries: RunQueries) -> RunResult:
        """
        Runs the tracker on the specified frames and queries.
        Returns the objects for each query and the time of every frame.

        Args:
            frames: The frames to run the tracker on.
            queries: The queries to run the tracker on.

        Returns:
            RunResult: A run result containing the objects and times for each query.
        """

        raise NotImplementedError("TrackerRuntime.run() is not implemented. Please implement the run() method in the tracker runtime implementation.")

    @property
    def tracker(self) -> Tracker:
        """Returns the tracker instance associated with this runtime."""
        return self._tracker

    def __enter__(self) -> Self:
        """Starts the tracker runtime."""
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None) -> None:
        """Stops the tracker runtime."""
        self.stop()

    @property
    def multiobject(self) -> bool:
        """Returns True if the tracker supports multiple objects, False otherwise."""
        return False

    @abstractmethod
    def stop(self) -> None:
        """Stops the tracker runtime."""
        raise NotImplementedError


class OnlineTrackerRuntime(TrackerRuntime):
    """Base class for online tracker runtime implementations.

    Tracker runtime is responsible for running the tracker executable and communicating
    with it.
    """

    def __init__(self, tracker: Tracker) -> None:
        """Creates a new tracker runtime instance.

        :param tracker: The tracker instance.
        :type tracker: Tracker
        """
        super().__init__(tracker)
        self._tracker = tracker

    @property
    def tracker(self) -> Tracker:
        """Returns the tracker instance associated with this runtime."""
        return self._tracker

    def __enter__(self) -> Self:
        """Starts the tracker runtime."""
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None) -> None:
        """Stops the tracker runtime."""
        self.stop()

    @property
    def multiobject(self) -> bool:
        """Returns True if the tracker supports multiple objects, False otherwise."""
        return False

    @abstractmethod
    def stop(self) -> None:
        """Stops the tracker runtime."""
        raise NotImplementedError

    @abstractmethod
    def restart(self) -> None:
        """Restarts the tracker runtime, usually starts a new process."""
        raise NotImplementedError

    @abstractmethod
    def initialize(self, frame: Frame, new: FrameObjects | None = None) -> tuple[FrameObjects, float]:
        """Initializes the tracker runtime with specified frame and objects. Returns the initial objects and the time it took to initialize the tracker.

        :param frame: The frame to initialize the tracker with.
        :param new: The objects to initialize the tracker with.

        :returns: tuple[FrameObjects, float] -- The initial objects and the time it took to initialize the tracker."""
        raise NotImplementedError

    @abstractmethod
    def update(self, frame: Frame, new: FrameObjects | None = None) -> tuple[FrameObjects, float]:
        """Updates the tracker runtime with specified frame and objects. Returns the
        updated objects and the time it took to update the tracker.

        :param frame: The frame to update the tracker with.
        :param new: The objects to update the tracker with.

        :returns: tuple[FrameObjects, float] -- The updated objects and the time it took to update the tracker.
        """
        raise NotImplementedError

    def run(self, frames: Iterable[Frame], queries: RunQueries) -> RunResult:
        """Runs the tracker on the given frames and queries.
        Returns a RunResult with the objects and times for each query.
        The online tracker runtime uses the interface defined by
        the initialize and update methods to run the tracker
        on the given frames and queries.

        :param frames: Iterable of frames (e.g. a ``list[Frame]`` or a
            :class:`vot.dataset.Sequence`).
        :param queries: The queries to run the tracker on.
        """

        statuses: list[list[ObjectStatus]] = []
        # Initialize statuses with empty lists for each query
        for i in range(len(queries)):
            statuses.append([])

        times: list[float] = []

        for i, frame in enumerate(frames):
            # Filter out objects appearing in the current frame
            new = [ObjectStatus(queries[j].state, queries[j].properties) for j in range(len(queries)) if queries[j].offset == i]

            try:
                if i == 0:
                    # ``frame`` is ``frames[0]`` here.
                    status, time = self.initialize(frame, new)
                else:
                    status, time = self.update(frame, new)
            except TrackerException as te:
                # Frames ``0 .. i - 1`` were answered; hand them to the caller with the error.
                te.partial = RunResult(statuses, times)
                raise

            times.append(time)

            # A single-object tracker may return a bare ObjectStatus instead of a list;
            # normalize, as indexing a bare status would yield its fields.
            if isinstance(status, ObjectStatus):
                status = [status]

            for j in range(len(queries)):
                if queries[j].offset <= i:
                    statuses[j].append(status[j])
                else:
                    statuses[j].append(ObjectStatus(Special(SpecialCode.UNKNOWN), {}))

        return RunResult(statuses, times)

class RealtimeTrackerRuntime(OnlineTrackerRuntime):
    """Base class for realtime tracker runtime implementations.

    Realtime tracker runtime is responsible for running the tracker executable and
    communicating with it while simulating given real-time constraints.
    """

    def __init__(self, runtime: OnlineTrackerRuntime, grace: int = 1, interval: float = 0.1,
                 late_objects: bool = False) -> None:
        """Initializes the realtime tracker runtime with specified tracker runtime,
        grace count and update interval.

        :param runtime: The tracker runtime to wrap.
        :param grace: How many calls after each initialization, the initialization
            included, may take longer than ``interval`` without frames being skipped. It
            is a count, not a time. After a later slow call the following frames repeat
            its result while the remaining delay is longer than ``interval``.
        :param interval: The time between two frames in seconds.
        :param late_objects: Whether objects may appear after the first frame. They are
            refused by default, as in the official toolkit."""
        if not isinstance(runtime, OnlineTrackerRuntime):
            raise ValueError("Runtime does not support online communication")

        super().__init__(runtime.tracker)
        self._runtime = runtime
        self._grace = grace
        self._interval = interval
        self._late_objects = late_objects
        self._countdown = 0
        self._time = 0
        self._status = None

    @property
    def multiobject(self) -> bool:
        """Returns True if the tracker supports multiple objects, False otherwise."""
        return self._runtime.multiobject

    def stop(self) -> None:
        """Stops the tracker runtime."""
        self._runtime.stop()
        self._time = 0
        self._status = None

    def restart(self) -> None:
        """Restarts the tracker runtime, usually starts a new process."""
        self._runtime.restart()
        self._time = 0
        self._status = None

    def initialize(self, frame: Frame, new: FrameObjects | None = None) -> tuple[FrameObjects, float]:
        """Initializes the tracker runtime with specified frame and objects. Returns the
        initial objects and the time it took to initialize the tracker.

        :param frame: The frame to initialize the tracker with.
        :param new: The objects to initialize the tracker with.

        :returns: tuple[FrameObjects, float] -- The initial objects and the time it took to initialize the tracker."""
        self._countdown = self._grace
        self._status = None

        status, time = self._runtime.initialize(frame, new)

        if time > self._interval:
            if self._countdown > 0:
                self._countdown = self._countdown - 1
                self._time = 0
            else:
                self._time = time - self._interval
                self._status = status
        else:
            self._time = 0

        return status, time

    def run(self, frames: Iterable[Frame], queries: RunQueries) -> RunResult:
        """Runs the tracker on the given frames and queries.

        :raises TrackerException: Before the first frame, if an object appears after it
            and ``late_objects`` is not set."""
        if not self._late_objects and any(query.offset > 0 for query in queries):
            raise self._late_objects_refused()

        return super().run(frames, queries)

    def _late_objects_refused(self) -> TrackerException:
        return TrackerException(
            "Realtime runs do not take objects that appear after the first frame; "
            "set late_objects in the realtime section of the experiment to allow them",
            tracker=self.tracker,
        )

    def update(self, frame: Frame, new: FrameObjects | None = None) -> tuple[FrameObjects, float]:
        """Updates the tracker runtime with specified frame and objects. Returns the
        updated objects and the time it took to update the tracker.

        Note that adding new objects is not supported in realtime tracker runtime, as a frame may be skipped
        if the tracker fails to update within the specified interval. With ``late_objects``
        a frame that brings new objects is always given to the tracker instead.

        :param frame: The frame to update the tracker with.
        :param new: The objects that appear in this frame, if any.

        :returns: tuple[FrameObjects, float] -- The updated objects and the time it took to update the tracker.
        :raises TrackerException: If ``new`` holds objects and ``late_objects`` is not set."""

        # isinstance, not ``len``: a bare ``ObjectStatus`` is a namedtuple.
        adds_objects = new is not None and not (isinstance(new, list) and len(new) == 0)

        if adds_objects and not self._late_objects:
            raise self._late_objects_refused()

        if self._time > self._interval and not adds_objects:
            self._time = self._time - self._interval
            # Replaying the last status; narrow for the type checker.
            assert self._status is not None, "Realtime cached status was not set yet"
            return self._status, 0
        self._status = None
        self._time = 0

        status, time = self._runtime.update(frame, new)

        if time > self._interval:
            if self._countdown > 0:
                self._countdown = self._countdown - 1
                self._time = 0
            else:
                self._time = time - self._interval
                self._status = status

        return status, time

# Importing the runtimes registers their protocols.
try:
    from vot.tracker import trax as trax
except OSError:
    pass
except ImportError:
    from vot import get_logger
    get_logger().warning("Unable to import support for TraX protocol")

from vot.tracker.folder import TrackerFolderRuntime as TrackerFolderRuntime
from vot.tracker.python import PythonRuntime as PythonRuntime

from vot.tracker.results import Trajectory as Trajectory, Results as Results
