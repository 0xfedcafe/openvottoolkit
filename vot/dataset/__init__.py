"""Dataset module provides an interface for accessing the datasets and sequences.

It also provides a set of utility functions for downloading and extracting datasets.
"""

# Deferred annotations: methods here shadow builtins (e.g. Dataset.list), which breaks
# annotations like ``-> list[str]`` on Python < 3.14.
from __future__ import annotations

import os

from abc import abstractmethod, ABC
from typing import Any, Mapping, Iterator, Callable, NamedTuple, TypeVar, overload

from PIL.Image import Image
import numpy as np
import numpy.typing as npt

from cachetools import cached, LRUCache

from lazy_object_proxy import Proxy

from vot.region import Region, Special, SpecialCode
from vot import ToolkitException
from vot.utilities import Registry

import cv2

#: A frame of a channel, 8 bits per value: height x width x 3 in RGB order, or height x
#: width for a single channel.
FrameImage = npt.NDArray[np.uint8]

#: The metadata of a sequence, typed per key: the properties of its metadata file as text,
#: the sizes, the length and the frame rate as int, and what its loader adds (DAVIS file
#: lists, the OTB table entry). The keys of the channels are built at runtime.
SequenceMetadata = dict[str, Any]

class DatasetException(ToolkitException):
    """Dataset and sequence related exceptions."""
    pass

_Item = TypeVar("_Item")

def pad_to_length(items: list[_Item], length: int, fill: _Item) -> list[_Item]:
    """Right-pad ``items`` in place to ``length`` with ``fill`` (no-op if already long enough)."""
    if len(items) < length:
        items += [fill] * (length - len(items))
    return items

def pad_single_frame_groundtruth(groundtruth: list[Region], channel_length: int) -> list[Region]:
    """Pad a single-annotated-frame testing sequence with unknowns for the remaining frames.

    Testing-split datasets annotate only the first frame; the rest are filled with the
    unknown special code so the unsupervised experiment can still run."""
    if len(groundtruth) == 1 and channel_length > 1:
        groundtruth.extend([Special(SpecialCode.UNKNOWN)] * (channel_length - 1))
    return groundtruth

class Channel(ABC):
    """Abstract representation of individual image channel, a sequence of images with
    uniform dimensions."""

    def __init__(self) -> None:
        """Base constructor for channel."""
        pass

    def __len__(self) -> int:
        """Returns the length of channel.

        :returns: Length of channel
        :rtype: int"""
        raise NotImplementedError()

    @abstractmethod
    def frame(self, index: int) -> FrameImage | None:
        """Returns frame object for the given index.

        :param index: Index of the frame
        :type index: int

        :returns: Frame object
        :rtype: Frame"""
        pass

    @abstractmethod
    def filename(self, index: int) -> str:
        """Returns filename for the given index of the channel sequence.

        :param index: Index of the frame
        :type index: int

        :returns: Filename of the frame
        :rtype: str"""
        pass

    @property
    @abstractmethod
    def size(self) -> tuple[int | None, int | None]:
        """Returns the size of the frames in the channel as a tuple (width, height)."""
        pass

    @property
    def disk_layout(self) -> tuple[str, str] | None:
        """Returns the ``(base_directory, filename_pattern)`` of the channel's on-disk
        frames, or ``None`` if the channel is not backed by files.

        Proxy channels delegate to the channel they wrap so the original layout survives
        transformations such as reversing or slicing."""
        return None

class Frame(object):
    """Frame object represents a single frame in the sequence.

    It provides access to the image data, groundtruth, tags and values as a wrapper
    around the sequence object.
    """

    def __init__(self, sequence: "Sequence", index: int) -> None:
        """Base constructor for frame object.

        :param sequence: Sequence object
        :type sequence: Sequence
        :param index: Index of the frame
        :type index: int

        :returns: Frame object
        :rtype: Frame"""
        self._sequence = sequence
        self._index = index

    @property
    def index(self) -> int:
        """Returns the index of the frame.

        :returns: Index of the frame
        :rtype: int"""
        return self._index

    @property
    def sequence(self) -> 'Sequence':
        """Returns the sequence object of the frame object.

        :returns: Sequence object
        :rtype: Sequence"""
        return self._sequence

    def channels(self) -> list[str]:
        """Returns the list of channels in the sequence.

        :returns: List of channels
        :rtype: list[str]"""
        return self._sequence.channels()

    def channel(self, channel: str | None = None) -> Channel | None:
        """Returns the channel object for the given channel name.

        :param channel: Name of the channel. Defaults to None.
        :type channel: str | None, optional
        """
        channelobj = self._sequence.channel(channel)
        if channelobj is None:
            return None
        return channelobj

    def filename(self, channel: str | None = None) -> str | None:
        """Returns the filename for the given channel name and frame index.

        :param channel: Name of the channel. Defaults to None.
        :type channel: str | None, optional

        :returns: Filename of the frame
        :rtype: str"""
        channelobj = self._sequence.channel(channel)
        if channelobj is None:
            return None
        return channelobj.filename(self._index)

    def image(self, channel: str | None = None) -> FrameImage | None:
        """Returns the image for the given channel name and frame index.

        :param channel: Name of the channel. Defaults to None.
        :type channel: str | None, optional

        :returns: Image object
        :rtype: npt.NDArray"""
        channelobj = self._sequence.channel(channel)
        if channelobj is None:
            return None
        return channelobj.frame(self._index)

    def objects(self) -> list[str]:
        """Returns the list of objects in the frame.

        :returns: List of object ids
        :rtype: list[str]"""
        return self._sequence.objects(self._index)

    def object(self, id: str) -> Region | None:
        """Returns the object region for the given object id and frame index, or
        ``None`` if the object is not visible in this frame.

        :param id: Id of the object

        :returns: Object region or ``None``."""
        return self._sequence.object(id, self._index)

    def groundtruth(self) -> Region | None:
        """Returns the groundtruth region for the frame, or ``None`` if no
        groundtruth is available for this frame."""
        return self._sequence.groundtruth(self._index)

    def tags(self) -> list[str]:
        """Returns the tags for the frame.

        :returns: List of tags
        :rtype: list[str]"""
        return self._sequence.tags(self._index)

    def values(self) -> Mapping[str, float]:
        """Returns the values for the frame.

        :returns: Mapping of values
        :rtype: Mapping[str, float]"""
        return self._sequence.values(self._index)

class SequenceIterator(object):
    """Sequence iterator provides an iterator interface for a :class:`Sequence`.

    Frames are constructed on demand and need the :class:`Sequence` for their metadata
    accessors.
    """

    def __init__(self, sequence: "Sequence") -> None:
        """Base constructor for sequence iterator.

        :param sequence: Sequence object
        """
        self._position: int = 0
        self._sequence = sequence

    def __iter__(self) -> "SequenceIterator":
        """Returns the iterator object."""
        return self

    def __next__(self) -> Frame:
        """Returns the next frame object in the sequence iterator."""
        if self._position >= len(self._sequence):
            raise StopIteration()
        index = self._position
        self._position += 1
        return Frame(self._sequence, index)

class InMemoryChannel(Channel):
    """In-memory channel represents a sequence of images with uniform dimensions.

    It is used to represent a sequence of images in memory.
    """

    def __init__(self) -> None:
        """Base constructor for in-memory channel."""
        super().__init__()
        self._images: list[FrameImage] = []
        self._width = 0
        self._height = 0
        self._depth = 0

    def append(self, image: FrameImage | Image) -> None:
        """Appends an image to the channel.

        :param image: Image object
        :type image: FrameImage | Image
        """
        if isinstance(image, Image):
            image = np.asarray(image)

        if len(image.shape) == 3:
            height, width, depth = image.shape
        elif len(image.shape) == 2:
            height, width = image.shape
            depth = 1
        else:
            raise DatasetException("Illegal image dimensions")

        if self._width > 0:
            if not (self._width == width and self._height == height):
                raise DatasetException("Size of images does not match")
            if not self._depth == depth:
                raise DatasetException("Channels of images does not match")
        else:
            self._width = width
            self._height = height
            self._depth = depth

        self._images.append(image)

    def __len__(self) -> int:
        """Returns the length of the sequence channel in number of frames.

        :returns: Length of the sequence channel
        :rtype: int"""
        return len(self._images)

    def frame(self, index: int) -> FrameImage | None:
        """Returns the frame object for the given index in the sequence channel.

        :param index: Index of the frame
        :type index: int

        :returns: Frame object
        :rtype: Frame"""
        if index < 0 or index >= len(self):
            return None

        return self._images[index]

    @property
    def size(self) -> tuple[int, int]:
        """Returns the size of the channel in the format (width, height)

        :returns: Size of the channel
        :rtype: tuple[int, int]"""
        return self._width, self._height

    def filename(self, index: int) -> str:
        """Thwows an exception as the sequence is available in memory and not in
        files."""
        raise DatasetException("Sequence is available in memory, image files not available")

class PatternFileListChannel(Channel):
    """Sequence channel implementation where each frame is stored in a file and all file
    names follow a specific pattern."""

    def __init__(self, path: str, start: int = 1, step: int = 1, end: int | None = None, check_files: bool = True) -> None:
        """Creates a new channel object.

        :param path: Path to the sequence
        :type path: str
        :param start: First frame index
        :type start: int, optional
        :param step: Step between frames
        :type step: int, optional
        :param end: Last frame index
        :type end: int, optional
        :param check_files: Check that files exist
        :type check_files: bool, optional

        :raises DatasetException: If the pattern is invalid
        :returns: Channel object
        :rtype: PatternFileListChannel"""
        super().__init__()
        base, pattern = os.path.split(path)
        self._base = base
        self._pattern = pattern
        self.__scan(pattern, start, step, end, check_files=check_files)

    @property
    def base(self) -> str:
        """Returns the base path of the sequence.

        :returns: Base path
        :rtype: str"""
        return self._base

    @property
    def pattern(self) -> str:
        """Returns the pattern of the sequence.

        :returns: Pattern
        :rtype: str"""
        return self._pattern

    @property
    def disk_layout(self) -> tuple[str, str]:
        """Returns the ``(base_directory, filename_pattern)`` of the channel's frames."""
        return self._base, self._pattern

    def __scan(self, pattern: str, start: int, step: int, end: int | None, check_files: bool = True) -> None:
        """Scans the sequence directory for files matching the pattern and stores the
        file names in the internal list. The pattern must contain a single %d
        placeholder for the frame index. The placeholder must be at the end of the
        pattern. The pattern may contain a file extension. If the pattern contains no
        file extension, .jpg is assumed. If end frame is specified, the scanning stops
        when the end frame is reached. If check_files is True, and end frame is set then
        files are checked to exist.

        :param pattern: Pattern
        :type pattern: str
        :param start: First frame index
        :type start: int
        :param step: Step between frames
        :type step: int
        :param end: Last frame index
        :type end: int
        :param check_files: Check that files exist
        :type check_files: bool, optional

        :raises DatasetException: If the pattern is invalid"""

        extension = os.path.splitext(pattern)[1]
        if not extension in {'.jpg', '.png'}:
            raise DatasetException("Invalid extension in pattern {}".format(pattern))

        i = start
        self._files: list[str] = []

        fullpattern = os.path.join(self.base, pattern)

        assert end is not None or check_files

        while True:
            image_file = os.path.join(fullpattern % i)

            if check_files and not os.path.isfile(image_file):
                break
            self._files.append(os.path.basename(image_file))
            i = i + step

            if end is not None and i > end:
                break

        if i <= start:
            raise DatasetException("Empty sequence, no frames found.")

        self._width: int | None = None
        self._height: int | None = None
        self._depth: int | None = None

        if os.path.isfile(self.filename(0)):
            im = cv2.imread(self.filename(0))

            if im is None:
                raise DatasetException("Failed to read image file {}".format(self.filename(0)))

            self._width = im.shape[1]
            self._height = im.shape[0]
            self._depth = im.shape[2]
        elif check_files:
            raise DatasetException("Failed to read image file {}".format(self.filename(0)))
        # Frames are not on disk: only their count is known (enough to analyse results);
        # the channel size stays unknown.

    def __len__(self) -> int:
        """Returns the number of frames in the sequence.

        :returns: Number of frames
        :rtype: int"""
        return len(self._files)

    def frame(self, index: int) -> FrameImage | None:
        """Returns the frame at the specified index as a numpy array. The image is
        loaded using OpenCV and converted to RGB color space if necessary.

        :param index: Frame index
        :type index: int

        :returns: Frame
        :rtype: npt.NDArray
        :raises DatasetException: If the index is out of bounds"""
        if index < 0 or index >= len(self):
            return None

        bgr = cv2.imread(self.filename(index))
        if bgr is None:
            raise DatasetException("Failed to read image file {}".format(self.filename(index)))

        # cv2 reads 8-bit images; its stub only says MatLike.
        # Check if the image is grayscale
        if len(bgr.shape) == 2:
            return np.asarray(bgr, dtype=np.uint8)

        return np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)

    @property
    def size(self) -> tuple[int | None, int | None]:
        """Returns the size of the frames in the sequence as a tuple (width, height)

        :returns: Size of the frames
        :rtype: tuple"""
        return self._width, self._height

    @property
    def width(self) -> int | None:
        """Returns the width of the frames in the sequence, or None when the frames are
        not on the disk.

        :returns: Width of the frames
        :rtype: int | None"""
        return self._width

    @property
    def height(self) -> int | None:
        """Returns the height of the frames in the sequence, or None when the frames are
        not on the disk.

        :returns: Height of the frames
        :rtype: int | None"""
        return self._height

    def filename(self, index: int) -> str:
        """Returns the filename of the frame at the specified index.

        :param index: Frame index
        :type index: int

        :returns: Filename
        :rtype: str"""
        if index < 0 or index >= len(self):
            raise DatasetException("Frame index out of bounds")

        return os.path.join(self.base, self._files[index])

class FrameList(object):
    """Abstract base for sequence-like containers: ``__len__`` / ``frame`` /
    ``__getitem__``.

    Iteration is provided by :class:`Sequence`, since :class:`Frame` objects need
    sequence-level access (channels, objects, groundtruth).
    """

    def __len__(self) -> int:
        """Returns the number of frames in the sequence."""
        raise NotImplementedError()

    def frame(self, index: int) -> Frame:
        """Returns the frame at the specified index."""
        raise NotImplementedError()

    def __getitem__(self, index: int) -> Frame:
        return self.frame(index)


class Sequence(FrameList):
    """A sequence is a list of frames (multiple channels) and a list of one or more
    annotated objects.

    It also contains additional metadata and per-frame information, such as tags and
    values.
    """

    def __iter__(self) -> SequenceIterator:
        """Returns an iterator over the frames in the sequence."""
        return SequenceIterator(self)

    def __init__(self, name: str) -> None:
        """Creates a new sequence with the specified name."""
        self._name = name

    @property
    def name(self) -> str:
        """Returns the name of the sequence.

        :returns: Name
        :rtype: str"""
        return self._name

    @property
    def identifier(self) -> str:
        """Returns the identifier of the sequence. The identifier is a string that
        uniquely identifies the sequence in the dataset. The identifier is usually the
        same as the name, but may be different if the name is not unique.

        :returns: Identifier
        :rtype: str"""
        return self._name

    @abstractmethod
    def metadata(self, name: str | None = None, default: object | None = None) -> object:
        """Returns the value of the specified metadata field. If the field does not
        exist, the default value is returned.

        :param name: Name of the metadata field, if None, returns the entire metadata dictionary
        :type name: str
        :param default: Default value
        :type default: object, optional

        :returns: Value of the metadata field
        :rtype: object"""
        raise NotImplementedError()

    @abstractmethod
    def channel(self, channel: str | None = None) -> Channel | None:
        """Returns the channel with the specified name or the default channel if no name
        is specified.

        :param channel: Name of the channel
        :type channel: str, optional

        :returns: Channel
        :rtype: Channel"""
        raise NotImplementedError()

    @abstractmethod
    def channels(self) -> list[str]:
        """Returns the names of all channels in the sequence.

        :returns: Names of all channels
        :rtype: set"""
        raise NotImplementedError()

    @abstractmethod
    def objects(self, index: int | None = None) -> list[str]:
        """Returns the names of all objects in the sequence.

        :returns: Names of all objects
        :rtype: set"""
        raise NotImplementedError()

    @overload
    def object(self, oid: str, index: None = None) -> list["Region"] | None: ...
    @overload
    def object(self, oid: str, index: int) -> Region | None: ...
    @abstractmethod
    def object(self, oid: str, index: int | None = None) -> Region | list["Region"] | None:
        """Returns the object with the specified name or identifier. If the index is
        specified, the object is returned only if it is visible in the frame at the
        specified index.

        :param id: Name or identifier of the object
        :type id: str
        :param index: Frame index
        :type index: int, optional

        :returns: Object
        :rtype: Region"""
        raise NotImplementedError()

    @overload
    def groundtruth(self, index: None = None) -> list[Region] | None: ...
    @overload
    def groundtruth(self, index: int) -> Region | None: ...
    @abstractmethod
    def groundtruth(self, index: int | None = None) -> Region | list[Region] | None:
        """Returns the ground truth region for the specified frame index or None if no
        ground truth is available for the frame or the frame index is out of bounds.
        This is a legacy method for compatibility with single-object datasets and should
        not be used in new code.

        :param index: Frame index
        :type index: int

        :returns: Ground truth region
        :rtype: Region"""
        raise NotImplementedError()

    @abstractmethod
    def tags(self, index: int | None = None) -> list[str]:
        """Returns the tags for the specified frame index or None if no tags are
        available for the frame or the frame index is out of bounds.

        :param index: Frame index
        :type index: int, optional

        :returns: List of tags
        :rtype: list"""
        raise NotImplementedError()

    def tag_mask(self, tag: str | None, collapse_empty: bool = False) -> list[bool] | None:
        """Per-frame boolean mask of frames carrying ``tag``, or ``None`` when ``tag`` is
        ``None`` (no filtering). With ``collapse_empty``, an all-``False`` mask also
        returns ``None`` so a tag matching no frame means "no filter" rather than "drop
        everything".

        :param tag: Tag to match, or None for no filtering
        :param collapse_empty: Treat a mask with no matches as None
        :returns: Per-frame mask or None
        :rtype: list[bool] | None"""
        if tag is None:
            return None
        mask = [tag in self.tags(i) for i in range(len(self))]
        if collapse_empty and not any(mask):
            return None
        return mask

    @overload
    def values(self, index: None = None) -> list[str]: ...
    @overload
    def values(self, index: int) -> Mapping[str, float]: ...
    @abstractmethod
    def values(self, index: int | None = None) -> list[str] | Mapping[str, float]:
        """Returns the values for the specified frame index or None if no values are
        available for the frame or the frame index is out of bounds.

        :param index: Frame index
        :type index: int, optional

        :returns: Dictionary of values
        :rtype: dict"""
        raise NotImplementedError()

    @property
    @abstractmethod
    def width(self) -> int:
        """Returns the width of the frames in the sequence in pixels.

        :returns: Width of the frames
        :rtype: int"""
        raise NotImplementedError()

    @property
    @abstractmethod
    def height(self) -> int:
        """Returns the height of the frames in the sequence in pixels.

        :returns: Height of the frames
        :rtype: int"""
        raise NotImplementedError()

    @property
    def size(self) -> tuple[int, int]:
        """Returns the size of the frames in the sequence in pixels as a tuple (width,
        height)

        :returns: Size of the frames
        :rtype: tuple"""
        return self.width, self.height

    def describe(self) -> dict[str, int]:
        """Returns a dictionary with information about the sequence.

        :returns: Dictionary with information
        :rtype: dict"""
        return dict(length=len(self), width=self.width, height=self.height)

class Dataset(object):
    """Base abstract class for a tracking dataset, a list of image sequences addressable
    by their names and interatable."""

    def __init__(self, sequences: Mapping[str, Sequence]) -> None:
        """Creates a new dataset with the specified sequences.

        :param sequences: Dictionary of sequences
        :type sequences: dict
        """
        self._sequences = sequences

    def __len__(self) -> int:
        """Returns the number of sequences in the dataset.

        :returns: Number of sequences
        :rtype: int"""
        return len(self._sequences)

    def __getitem__(self, key: str) -> Sequence:
        """Returns the sequence with the specified name.

        :param key: Sequence name
        :type key: str

        :returns: Sequence
        :rtype: Sequence"""
        return self._sequences[key]

    def __contains__(self, key: str) -> bool:
        """Returns true if the dataset contains a sequence with the specified name.

        :param key: Sequence name
        :type key: str

        :returns: True if the dataset contains the sequence
        :rtype: bool"""
        return key in self._sequences

    def __iter__(self) -> Iterator[Sequence]:
        """Returns an iterator over the sequences in the dataset.

        :returns: Iterator
        :rtype: DatasetIterator"""
        return iter(self._sequences.values())

    def list(self) -> list[str]:
        """Returns a list of unique sequence names.

        :returns: List of sequence names
        :rtype: list[str]"""
        return list(self._sequences.keys())

    def keys(self) -> list[str]:
        """Returns a list of unique sequence names.

        :returns: List of sequence names
        :rtype: list[str]"""
        return list(self._sequences.keys())

class SequenceData(NamedTuple):
    """The data of a sequence, as a loader reads it."""

    channels: Mapping[str, Channel]
    objects: dict[str, list[Region]]
    tags: dict[str, list[bool]]
    values: dict[str, list[float]]
    length: int

from vot import config

@cached(LRUCache(maxsize=config.sequence_cache_size))
def _cached_loader(sequence: "BasedSequence") -> SequenceData:
    """Loads the sequence data from the sequence object.

    This function serves as a cache for the sequence data and is only called if the
    sequence data is not already loaded. The cache is implemented as a LRU cache with a
    maximum size specified in the configuration.
    """
    return sequence._loader(sequence._metadata)

class BasedSequence(Sequence):
    """This class implements the caching of the sequence data.

    The sequence data is loaded only when it is needed.
    """

    def __init__(self, name: str, loader: Callable[[SequenceMetadata], SequenceData],
                 metadata: SequenceMetadata | None = None) -> None:
        """Initializes the sequence.

        :param name: Sequence name
        :type name: str
        :param loader: Loader function that takes the metadata as an argument and returns a SequenceData object
        :type loader: callable
        :param metadata: Sequence metadata. Defaults to None.
        :type metadata: dict, optional

        :raises ValueError: If the loader is not callable"""
        super().__init__(name)
        self._loader = loader
        self._metadata: SequenceMetadata = metadata if metadata is not None else {}

    def __preload(self) -> SequenceData:
        """Loads the sequence data if needed.

        This is an internal function that should not be called directly. It calles a
        cached loader function that is implemented as a LRU cache with a configurable
        maximum size.
        """
        return _cached_loader(self)

    def metadata(self, name: str | None = None, default: object | None = None) -> object:
        """Returns the metadata value with the specified name.

        :param name: Metadata name
        :type name: str, optional, if None, returns the entire metadata dictionary
        :param default: Default value. Defaults to None.
        :type default: object, optional

        :returns: Metadata value
        :rtype: object"""
        if name is None:
            return self._metadata.copy()
        return self._metadata.get(name, default)

    def channels(self) -> list[str]:
        """Returns a list of channel names in the sequence.

        :returns: List of channel names
        :rtype: list[str]"""
        data = self.__preload()
        return list(data.channels.keys())

    def channel(self, channel: str | None = None) -> Channel:
        """Returns the channel with the specified name. If the channel name is not
        specified, the default channel is returned.

        :param channel: Channel name. Defaults to None.
        :type channel: str, optional

        :returns: Channel
        :rtype: Channel"""
        data = self.__preload()
        if channel is None:
            channel = self.metadata("channel.default")  # type: ignore
        if channel is None:
            raise DatasetException(
                "Sequence '{}' has no default channel configured".format(self.name))
        result = data.channels.get(channel, None)
        if result is None:
            raise DatasetException(
                "Sequence '{}' has no channel '{}' (available: {})".format(
                    self.name, channel, sorted(data.channels.keys())))
        return result

    def frame(self, index: int) -> Frame:
        """Returns the frame with the specified index in the sequence as a Frame object.

        :param index: Frame index
        :type index: int

        :returns: Frame
        :rtype: Frame"""
        return Frame(self, index)

    def objects(self, index: int | None = None) -> list[str]:
        """Returns a list of object ids in the sequence.

        :returns: List of object ids
        :rtype: list[str]"""
        data = self.__preload()
        if index is None:
            return list(data.objects.keys())
        return [o for o, states in data.objects.items() if states[index] is not None]

    @overload
    def object(self, oid: str, index: None = None) -> list[Region] | None: ...
    @overload
    def object(self, oid: str, index: int) -> Region | None: ...
    def object(self, oid: str, index: int | None = None) -> Region | list[Region] | None:
        """Returns the object with the specified id. If the index is specified, the
        object is returned as a Region object.

        :param oid: Object id
        :type oid: str
        :param index: Frame index. Defaults to None.
        :type index: int, optional

        :returns: Object region
        :rtype: Region"""
        data = self.__preload()
        obj = data.objects.get(oid, None)
        if index is None:
            return obj
        if obj is None:
            return None
        return obj[index]

    @overload
    def groundtruth(self, index: None = None) -> list[Region] | None: ...
    @overload
    def groundtruth(self, index: int) -> Region | None: ...
    def groundtruth(self, index: int | None = None) -> Region | list[Region] | None:
        """Returns the groundtruth object. If the index is specified, the object is
        returned as a Region object. If the sequence contains more than one object, an
        exception is raised. If more objects are present, this method ignores special
        objects.

        :param index: Frame index. Defaults to None.
        :type index: int, optional

        :returns: Groundtruth region
        :rtype: Region"""
        objids = self.objects()

        if len(objids) != 1:
            # Filter special objects first
            objids = [o for o in objids if not o.startswith("_")]
            if len(objids) != 1:
                raise DatasetException("More than one object in sequence")

        oid = next(iter(objids))
        return self.object(oid, index)

    def tags(self, index: int | None = None) -> list[str]:
        """Returns a list of tags in the sequence. If the index is specified, only the
        tags that are present in the frame with the specified index are returned.

        :param index: Frame index. Defaults to None.
        :type index: int, optional

        :returns: List of tags
        :rtype: list[str]"""
        data = self.__preload()
        if index is None:
            return list(data.tags.keys())
        return [t for t, sq in data.tags.items() if sq[index]]

    @overload
    def values(self, index: None = None) -> list[str]: ...
    @overload
    def values(self, index: int) -> Mapping[str, float]: ...
    def values(self, index: int | None = None) -> list[str] | Mapping[str, float]:
        """Returns a list of values in the sequence. If the index is specified, only the
        values that are present in the frame with the specified index are returned.

        :param index: Frame index. Defaults to None.
        :type index: int, optional

        :returns: List of values
        :rtype: list[float]"""
        data = self.__preload()
        if index is None:
            return list(data.values.keys())
        return {v: sq[index] for v, sq in data.values.items()}

    @property
    def size(self) -> tuple[int, int]:
        """Returns the sequence size as a tuple (width, height)

        :returns: Sequence size
        :rtype: tuple"""
        return self.width, self.height

    @property
    def width(self) -> int:
        """Returns the sequence width."""
        self.__preload()  # loads width and height into the metadata
        width = self._metadata.get("width")
        if width is None:
            raise DatasetException("Sequence '{}' has no width metadata".format(self.name))
        return width

    @property
    def height(self) -> int:
        """Returns the sequence height."""
        self.__preload()  # loads width and height into the metadata
        height = self._metadata.get("height")
        if height is None:
            raise DatasetException("Sequence '{}' has no height metadata".format(self.name))
        return height

    def __len__(self) -> int:
        """Returns the sequence length in frames.

        :returns: Sequence length
        :rtype: int"""
        data = self.__preload()
        return data.length

class InMemorySequence(Sequence):
    """An in-memory sequence that can be used to construct a sequence programmatically
    and store it do disk. Used mainly for testing and debugging.

    Only single object sequences are supported at the moment.
    """

    def __init__(self, name: str, channels: list[str]) -> None:
        """Creates a new in-memory sequence.

        :param name: Sequence name
        :type name: str
        :param channels: List of channel names
        :type channels: list

        :raises DatasetException: If images are not provided for all channels"""
        super().__init__(name)
        self._channels: dict[str, InMemoryChannel] = {c: InMemoryChannel() for c in channels}
        self._tags: dict[str, list[bool]] = {}
        self._values: dict[str, list[float]] = {}
        self._groundtruth: list[Region] = []

    def append(self, images: Mapping[str, FrameImage | Image], region: "Region", tags: set[str] | None = None,
               values: dict[str, float] | None = None) -> None:
        """Appends a new frame to the sequence. The frame is specified by a dictionary
        of images, a region and optional tags and values.

        :param images: Dictionary of images
        :type images: dict
        :param region: Region
        :type region: Region
        :param tags: List of tags
        :type tags: set, optional
        :param values: Dictionary of values
        :type values: dict, optional
        """

        if not set(images.keys()).issuperset(self._channels.keys()):
            raise DatasetException("Images not provided for all channels")

        for k, channel in self._channels.items():
            channel.append(images[k])

        if tags is None:
            tags = set()
        else:
            tags = set(tags)
        for tag in tags:
            if not tag in self._tags:
                self._tags[tag] = [False] * len(self)
            self._tags[tag].append(True)
        for tag in set(self._tags.keys()).difference(tags):
                self._tags[tag].append(False)

        if values is None:
            values = dict()
        for name, value in values.items():
            if not name in self._values:
                self._values[name] = [0] * len(self)
            self._values[name].append(value)
        for name in set(self._values.keys()).difference(values.keys()):
                self._values[name].append(0)

        self._groundtruth.append(region)

    def metadata(self, name: str | None = None, default: object | None = None) -> object:
        """Returns the value of the specified metadata field. If the field does not
        exist, the default value is returned.

        :param name: Name of the metadata field, if None, returns the entire metadata dictionary
        :type name: str
        :param default: Default value
        :type default: object, optional

        :returns: Value of the metadata field
        :rtype: object"""
        if name is None:
            return dict(width=self.width, height=self.height)
        return default

    def channel(self, channel : str | None = None) -> InMemoryChannel | None:
        """Returns the specified channel object.

        :param channel: Channel name
        :type channel: str

        :returns: Channel object
        :rtype: Channel"""
        if channel is None:
            # The default channel is the first one.
            return next(iter(self._channels.values()), None)
        return self._channels.get(channel, None)


    def frame(self, index : int) -> "Frame":
        """Returns the specified frame. The frame is returned as a Frame object.

        :param index: Frame index
        :type index: int

        :returns: Frame object
        :rtype: Frame"""
        return Frame(self, index)

    @overload
    def groundtruth(self, index: None = None) -> list[Region] | None: ...
    @overload
    def groundtruth(self, index: int) -> Region | None: ...
    def groundtruth(self, index: int | None = None) -> Region | list[Region] | None:
        """Returns the groundtruth object. If the index is specified, the object is
        returned as a Region object. If the sequence contains more than one object, an
        exception is raised. If the index is not specified, the groundtruth object is
        returned as a Region object. If the sequence contains more than one object, an
        exception is raised.

        :param index: Frame index. Defaults to None.
        :type index: int, optional

        :returns: Groundtruth object
        :rtype: Region"""
        if index is None:
            return self._groundtruth
        return self._groundtruth[index]

    @overload
    def object(self, oid: str, index: None = None) -> list["Region"] | None: ...
    @overload
    def object(self, oid: str, index: int) -> Region | None: ...
    def object(self, oid: str, index: int | None = None) -> Region | list["Region"] | None:
        """Returns the specified object. If the index is specified, the object is
        returned as a Region object. If the sequence contains more than one object, an
        exception is raised. If the index is not specified, the groundtruth object is
        returned as a Region object. If the sequence contains more than one object, an
        exception is raised.

        :param oid: Object id
        :type oid: str
        :param index: Frame index. Defaults to None.
        :type index: int, optional

        :returns: Object
        :rtype: Region"""
        if oid != "object":
            return None

        if index is None:
            return self._groundtruth
        return self._groundtruth[index]

    def objects(self, index: int | None = None) -> list[str]:
        """Returns a list of object ids. If the index is specified, only the objects
        that are present in the frame with the specified index are returned.

        Since only single object sequences are supported, the only object id that is returned is "object".

        :param index: Frame index. Defaults to None.
        :type index: int, optional
        """
        return ["object"]

    def tags(self, index: int | None = None) -> list[str]:
        """Returns a list of tags in the sequence. If the index is specified, only the
        tags that are present in the frame with the specified index are returned.

        :param index: Frame index. Defaults to None.
        :type index: int, optional

        :returns: List of tags
        :rtype: list[str]"""
        if index is None:
            return list(self._tags.keys())
        return [t for t, sq in self._tags.items() if sq[index]]

    @overload
    def values(self, index: None = None) -> list[str]: ...
    @overload
    def values(self, index: int) -> Mapping[str, float]: ...
    def values(self, index: int | None = None) -> list[str] | Mapping[str, float]:
        """Returns a list of values in the sequence. If the index is specified, only the
        values that are present in the frame with the specified index are returned.

        :param index: Frame index. Defaults to None.
        :type index: int, optional

        :returns: List of values
        :rtype: list[str]"""
        if index is None:
            return list(self._values.keys())
        return {v: sq[index] for v, sq in self._values.items()}

    def __len__(self) -> int:
        """Returns the sequence length in frames.

        :returns: Sequence length
        :rtype: int"""
        return len(self._groundtruth)

    @property
    def width(self) -> int:
        """Returns the sequence width.

        :returns: Sequence width
        :rtype: int"""
        chan = self.channel()
        return chan.size[0] if chan else 0

    @property
    def height(self) -> int:
        """Returns the sequence height.

        :returns: Sequence height
        :rtype: int"""
        chan = self.channel()
        return chan.size[1] if chan else 0

    @property
    def size(self) -> tuple[int, int]:
        """Returns the sequence size as a tuple (width, height)

        :returns: Sequence size
        :rtype: tuple"""
        chan = self.channel()
        return chan.size if chan else (0, 0)

    def channels(self) -> list[str]:
        """Returns a list of channel names.

        :returns: List of channel names
        :rtype: list[str]"""
        return list(self._channels.keys())

def download_bundle(url: str, path: str = ".") -> None:
    """Downloads a dataset bundle as a ZIP file and decompresses it.

    :param url: Source bundle URL
    :type url: str
    :param path: Destination directory. Defaults to ".".
    :type path: str, optional

    :raises DatasetException: If the bundle cannot be downloaded or is not supported."""

    from vot.utilities.net import download_uncompress, NetworkException
    from vot import get_logger

    if not url.endswith(".zip"):
        raise DatasetException("Unknown bundle format")

    get_logger().info('Downloading sequence bundle from "%s". This may take a while ...', url)

    try:
        download_uncompress(url, path)
    except NetworkException as e:
        raise DatasetException("Unable do download dataset bundle, Please try to download the bundle manually from {} and uncompress it to {}'".format(url, path)) from e
    except IOError as e:
        raise DatasetException("Unable to extract dataset bundle, is the target directory writable and do you have enough space?") from e

# Legacy reader is registered last, otherwise it will cause problems
# TODO: implement explicit ordering of readers
def read_legacy_sequence(path: str) -> Sequence | None:
    """Wrapper around the legacy sequence reader."""
    from vot.dataset.common import read_sequence_legacy
    return read_sequence_legacy(path)


sequence_indexer = Proxy(lambda : Registry("indexer"))
sequence_reader = Proxy(lambda : Registry("loader"))

def download_dataset(url: str, path: str) -> None:
    """Downloads a dataset from a given url or an alias.

    :param url: URL to the data bundle or metadata description file
    :type url: str
    :param path: Destination directory
    :type path: str

    :raises DatasetException: If the dataset is not found or a network error occured"""
    from urllib.parse import urlsplit

    res = urlsplit(url)

    if res.scheme in ["http", "https"]:
        if res.path.endswith(".json"):
            from .common import download_dataset_meta
            download_dataset_meta(url, path)
            return
        else:
            download_bundle(url, path)
            return
        
    dataset_downloader = Registry("downloader")

    if url in dataset_downloader:
        dataset_downloader.get_class(url)(path)
        return

    raise DatasetException("Illegal dataset identifier: {}".format(url))


def load_dataset(path: str) -> Dataset:
    """Loads a dataset from a local directory.

    :param path: The path to the local dataset data
    :type path: str

    :raises DatasetException: When a folder does not exist or the format is not recognized.
    :returns: Dataset object
    :rtype: Dataset"""

    from collections import OrderedDict
    from vot import get_logger

    sequence_list = None

    logger = get_logger()

    for _, indexer in sequence_indexer.items():
        logger.debug("Attempting to index sequences with {}.{}".format(indexer.__module__, indexer.__name__))
        sequence_list = indexer(path)
        if sequence_list is not None:
            break

    if sequence_list is None or len(sequence_list) == 0:
        raise DatasetException("Unable to locate sequences in {}".format(path))

    sequences: OrderedDict[str, Sequence] = OrderedDict()

    logger.debug("Loading sequences...")

    for sequence_id in sequence_list:
        sequence_path = sequence_id.strip()
        if not os.path.isabs(sequence_id):
            sequence_path = os.path.join(path, sequence_id)
        sequence = load_sequence(sequence_path)
        sequences[sequence.name] = sequence

    logger.debug("Found %d sequences in dataset" % len(sequence_list))

    return Dataset(sequences)

def load_sequence(path: str) -> Sequence:
    """Loads a sequence from a given path (directory), tries to guess the format of the
    sequence.

    :param path: The path to the local sequence data
    :type path: str

    :raises DatasetException: If an loading error occures, unsupported format or other issues.
    :returns: Sequence object
    :rtype: Sequence"""
    from vot import get_logger

    for _, loader in sequence_reader.items():
        sequence = loader(path)
        if sequence is not None:
            get_logger().debug("Loaded sequence with {}.{}".format(loader.__module__, loader.__name__))
            return sequence

    raise DatasetException("Unable to load sequence, unknown format or unsupported sequence: {}".format(path))
