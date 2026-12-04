"""Network utilities for the toolkit."""

import os
import re
import shutil
import tempfile
import time
import typing
from dataclasses import dataclass
from urllib.parse import urlparse, urljoin

import requests

from vot import ToolkitException, get_logger

HTTP_OK = 200
HTTP_PARTIAL_CONTENT = 206

#: Statuses of a temporary condition (rate limiting, server trouble) worth another try.
TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})

DEFAULT_CHUNK_SIZE = 1024 * 32
DEFAULT_RETRIES = 10

#: Called with the position reached and the total size, both in bytes.
ProgressCallback = typing.Callable[[int, int], None]

GOOGLE_DRIVE_HOST = "https://docs.google.com"


class NetworkException(ToolkitException):
    """Exception raised when a network error occurs."""
    pass


def range_start(response: requests.Response) -> int | None:
    """The first byte of a partial response, from its ``Content-Range: bytes a-b/n``
    header, or ``None`` without one."""
    match = re.match(r"bytes (\d+)-", response.headers.get("Content-Range", ""))
    return int(match.group(1)) if match else None


def get_base_url(url: str) -> str:
    """Returns the base url of a given url.

    :param url: The url to parse.
    :type url: str

    :returns: The base url.
    :rtype: str"""
    return url.rsplit('/', 1)[0]


def is_absolute_url(url: str) -> bool:
    """Returns True if the given url is absolute.

    :param url: The url to parse.
    :type url: str

    :returns: True if the url is absolute, False otherwise.
    :rtype: bool"""
    return bool(urlparse(url).netloc)


def join_url(url_base: str, url_path: str) -> str:
    """Joins a base url with a path.

    :param url_base: The base url.
    :type url_base: str
    :param url_path: The path to join.
    :type url_path: str

    :returns: The joined url.
    :rtype: str"""
    if is_absolute_url(url_path):
        return url_path

    return urljoin(url_base, url_path)


def get_url_from_gdrive_confirmation(contents: str) -> str:
    """Returns the url of a google drive file from the confirmation page.

    :param contents: The contents of the confirmation page.
    :type contents: str

    :returns: The url of the file.
    :rtype: str"""
    url = ''

    for line in contents.splitlines():
        link = re.search(r'href="(\/uc\?export=download[^"]+)', line)
        if link:
            url = GOOGLE_DRIVE_HOST + link.groups()[0]
            return url.replace('&amp;', '&')

        confirmation = re.search('confirm=([^;&]+)', line)
        if confirmation:
            return re.sub(r'confirm=([^;&]+)', r'confirm=' + confirmation.groups()[0], url)

        download_url = re.search(r'"downloadUrl":"([^"]+)', line)
        if download_url:
            url = download_url.groups()[0]
            return url.replace('\\u003d', '=').replace('\\u0026', '&')

    raise NetworkException("Unable to retrieve google drive confirmation url")


def is_google_drive_url(url: str) -> bool:
    """Returns True if the given url is a google drive url.

    :param url: The url to parse.
    :type url: str

    :returns: True if the url is a google drive url, False otherwise.
    :rtype: bool"""
    return re.match(r'^https?://drive.google.com/uc\?id=.*$', url) is not None


def download_json(url: str) -> dict[str, typing.Any]:
    """Downloads a JSON file from the given url.

    :param url: The url to parse.
    :type url: str

    :returns: The JSON content.
    :rtype: dict"""
    try:
        return requests.get(url).json()
    except requests.exceptions.RequestException as e:
        raise NetworkException("Unable to read JSON file {}".format(e))


@dataclass(frozen=True)
class RetryPolicy:
    """When a request that got a transient status is repeated, and after how long."""

    attempts: int = DEFAULT_RETRIES
    statuses: frozenset[int] = TRANSIENT_STATUSES
    backoff_base: float = 2
    max_delay: float = 30

    def allows(self, status: int, attempt: int) -> bool:
        """Whether a response with ``status`` is tried again after ``attempt`` retries."""
        return status in self.statuses and attempt < self.attempts

    def delay(self, response: requests.Response, attempt: int) -> float:
        """Seconds to wait before retry number ``attempt`` (from 1): what the server asks
        for in ``Retry-After``, otherwise an exponential back-off up to ``max_delay``."""
        retry_after = response.headers.get("Retry-After", "")
        if retry_after.isdigit():
            return float(retry_after)

        return min(self.backoff_base ** attempt, self.max_delay)


class _DownloadSink:
    """Write destination for :func:`download`: a path (written through a temporary file
    and copied over on success) or an open binary handle."""

    def __init__(self, output: str | typing.IO[bytes]) -> None:
        """Open the underlying write handle for the given path or file handle."""
        if isinstance(output, str):
            self._destination: str | None = output
            self._handle: typing.IO[bytes] = tempfile.NamedTemporaryFile(delete=False)
            self._tempfile: str | None = self._handle.name
        else:
            self._destination = None
            self._handle = output
            self._tempfile = None

    @property
    def handle(self) -> typing.IO[bytes]:
        """The binary handle that download chunks are written to."""
        return self._handle

    def reset(self) -> None:
        """Rewind to the start before a fresh (non-resumable) retry."""
        self._handle.seek(0)

    def commit(self) -> None:
        """Finalize a successful download, copying the temp file onto the destination path."""
        if self._destination is not None and self._tempfile is not None:
            self._handle.close()
            shutil.copy(self._tempfile, self._destination)

    def cleanup(self) -> None:
        """Remove the temporary file, if one was used."""
        if self._tempfile is not None and os.path.exists(self._tempfile):
            try:
                os.remove(self._tempfile)
            except OSError:
                pass


class _Transfer:
    """One download: asks for the url until a response carries the file, then copies its
    body, resuming or starting over when the connection breaks."""

    def __init__(self, session: requests.Session, url: str, callback: ProgressCallback | None,
                 chunk_size: int, retry: int) -> None:
        self._session = session
        self._url = url
        self._callback = callback
        self._chunk_size = chunk_size

        self._policy = RetryPolicy(attempts=retry)
        self._restarts = retry

        self._position = 0
        self._total = 0
        self._progress = False

    def open(self) -> requests.Response:
        """Returns the response that carries the file. Transient statuses are waited
        out, and the confirmation pages of Google Drive are followed."""
        follows_confirmations = is_google_drive_url(self._url)
        attempt = 0

        while True:
            response = self._request()

            status = response.status_code
            if status != HTTP_OK:
                if not self._policy.allows(status, attempt):
                    raise NetworkException("File not available (HTTP {}) for {}".format(status, self._url))

                attempt += 1
                self._wait(response, attempt)
                continue

            is_file = 'Content-Disposition' in response.headers
            if is_file or not follows_confirmations:
                return response

            self._url = get_url_from_gdrive_confirmation(response.text)

    def size(self, response: requests.Response) -> int:
        """The size of the file in bytes, as the response declares it."""
        declared = response.headers.get('Content-Length')
        if declared is None:
            raise NetworkException("Content-Length header missing for {}".format(self._url))

        return int(declared)

    def receive(self, response: requests.Response, sink: _DownloadSink, total: int) -> None:
        """Copies the body of the response to the sink until all ``total`` bytes arrived."""
        self._total = total
        self._position = 0

        while True:
            self._progress = False

            try:
                self._copy(response, sink)

                if self._position < self._total:
                    raise requests.exceptions.RequestException("Connection closed")

                sink.commit()
                return

            except requests.exceptions.RequestException as error:
                if self._progress:
                    response = self._resume(sink, error)
                else:
                    response = self._restart(sink, error)

    def _request(self, headers: dict[str, str] | None = None) -> requests.Response:
        """Asks for the url; the body of the response is read later, in chunks."""
        return self._session.get(self._url, stream=True, headers=headers, allow_redirects=True)

    def _wait(self, response: requests.Response, attempt: int) -> None:
        """Sleeps for as long as the policy says before retry number ``attempt``."""
        delay = self._policy.delay(response, attempt)

        get_logger().warning("HTTP %d for %s, retrying in %.0fs (%d/%d)",
                             response.status_code, self._url, delay, attempt, self._policy.attempts)

        response.close()
        time.sleep(delay)

    def _copy(self, response: requests.Response, sink: _DownloadSink) -> None:
        """Writes the chunks of a response to the sink and reports the position."""
        for chunk in response.iter_content(chunk_size=self._chunk_size):
            sink.handle.write(chunk)

            self._position += len(chunk)
            self._progress = True

            if self._callback:
                self._callback(self._position, self._total)

    def _resume(self, sink: _DownloadSink, error: Exception) -> requests.Response:
        """Asks for the rest of the file, from the position reached so far. A server that
        ignores the range sends the whole file, which then replaces what was received; a
        part that does not start at the position, or any other answer, counts as a failed
        attempt."""
        get_logger().warning("Error when downloading file, trying to resume download")

        headers = {'Range': f'bytes={self._position}-'} if self._position > 0 else None
        response = self._request(headers)

        if response.status_code == HTTP_PARTIAL_CONTENT and range_start(response) == self._position:
            return response

        if response.status_code == HTTP_OK:
            # The whole file again is a new start and counts as one, so that a server that
            # ignores the range and keeps breaking off cannot keep the download going.
            self._count_restart(error, response)
            sink.reset()
            self._position = 0
            return response

        response.close()
        return self._restart(sink, error)

    def _count_restart(self, error: Exception, response: requests.Response | None = None) -> None:
        """Uses up one start from the beginning; fails when none are left, closing the
        response that would have carried it."""
        self._restarts -= 1
        if self._restarts < 1:
            if response is not None:
                response.close()
            raise NetworkException("Unable to download file {}".format(error))

    def _restart(self, sink: _DownloadSink, error: Exception) -> requests.Response:
        """Asks for the file again from its start, as long as restarts are left. Transient
        statuses are waited out as for the first request."""
        get_logger().warning("Error when downloading file, retrying")

        self._count_restart(error)
        response = self.open()

        sink.reset()
        self._position = 0
        return response


def download(url: str, output: str | typing.IO[bytes], callback: ProgressCallback | None = None,
             chunk_size: int = DEFAULT_CHUNK_SIZE, retry: int = DEFAULT_RETRIES) -> str | typing.IO[bytes]:
    """Downloads a file from the given url, including Google Drive urls. Reports the
    progress to the callback and resumes the download if the connection is closed.

    :param url: The url to parse.
    :type url: str
    :param output: The output file path or file handle.
    :type output: str
    :param callback: The callback function for progress report.
    :type callback: function
    :param chunk_size: The chunk size for download.
    :type chunk_size: int
    :param retry: The number of retries.
    :type retry: int

    :raises NetworkException: If the file is not available."""
    with requests.session() as session:
        transfer = _Transfer(session, url, callback, chunk_size, retry)

        response = transfer.open()
        total = transfer.size(response)

        sink = _DownloadSink(output)
        try:
            transfer.receive(response, sink, total)
        except IOError as e:
            raise NetworkException("Local I/O Error when downloading file: %s" % e)
        finally:
            sink.cleanup()

        return output


def download_uncompress(url: str, path: str) -> None:
    """Downloads a file from the given url and uncompress it to the given path.

    :param url: The url to parse.
    :type url: str
    :param path: The path to uncompress the file.
    :type path: str

    :raises NetworkException: If the file is not available."""
    from vot.utilities import extract_files

    _, extension = os.path.splitext(urlparse(url).path)
    with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as handle:
        archive = handle.name

    try:
        download(url, archive)
        extract_files(archive, path)
    finally:
        if os.path.exists(archive):
            os.unlink(archive)
