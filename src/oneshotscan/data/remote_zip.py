"""Bounded HTTP range access to the public UVDoc data archives."""

from collections.abc import Callable
import http.client
import io
from pathlib import PurePosixPath
import re
from urllib.parse import urlsplit
from urllib.request import Request
import zipfile


UVDOC_RAW_URL = "https://igl.ethz.ch/projects/uvdoc/UVDoc_raw.zip"
UVDOC_BENCHMARK_URL = "https://igl.ethz.ch/projects/uvdoc/UVDoc_benchmark.zip"
UVDOC_TRAINING_URL = "https://igl.ethz.ch/projects/uvdoc/UVDoc_final.zip"
WARPDOC_URL = (
    "https://drive.usercontent.google.com/download?"
    "id=1UHzgERrRR6E08bpL1AyCzD01bFczlAVP&export=download&confirm=t"
)
_ALLOWED_ARCHIVES = frozenset(
    {UVDOC_RAW_URL, UVDOC_BENCHMARK_URL, UVDOC_TRAINING_URL, WARPDOC_URL}
)


class _HTTPSRangeOpener:
    def __init__(self, url: str) -> None:
        self.url = url
        self.connection = None

    def __call__(self, request: Request, *, timeout: float):
        if request.full_url != self.url:
            raise ValueError("Unexpected range-request destination")

        destination = urlsplit(self.url)

        if self.connection is None:
            self.connection = http.client.HTTPSConnection(
                destination.hostname, timeout=timeout
            )

        headers = dict(request.header_items())
        headers["Accept-Encoding"] = "identity"
        headers["User-Agent"] = "Python-urllib/3.13"
        target = destination.path
        if destination.query:
            target += "?" + destination.query
        self.connection.request(request.get_method(), target, headers=headers)
        response = self.connection.getresponse()
        response.url = self.url
        return response

    def close(self) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None


class RangeReader(io.RawIOBase):
    """Expose an official UVDoc ZIP with a hard charged-transfer budget."""

    def __init__(
        self,
        *,
        budget_bytes: int,
        url: str = UVDOC_RAW_URL,
        opener: Callable | None = None,
        timeout: float = 60.0,
        retries: int = 2,
    ) -> None:
        super().__init__()

        if url not in _ALLOWED_ARCHIVES:
            raise ValueError("Unsupported UVDoc archive destination")

        if budget_bytes < 1 or timeout <= 0 or not 0 <= retries <= 3:
            raise ValueError("Positive transfer budget and timeout required")

        self.budget_bytes = budget_bytes
        self.received_bytes = 0
        self.charged_bytes = 0
        self.failed_requests = 0
        self.retries = retries
        self.requests = 0
        self.position = 0
        self._cache_start = 0
        self._cache_data = b""
        self.timeout = timeout
        self.opener = opener or _HTTPSRangeOpener(url)
        self.url = url
        request = Request(self.url, method="HEAD")

        for attempt in range(self.retries + 1):
            try:
                with self.opener(request, timeout=self.timeout) as response:
                    self._check_destination(response)

                    if response.status != 200:
                        raise ValueError("Unexpected archive HEAD response")

                    self.size = int(response.headers["Content-Length"])
                    self.etag = response.headers.get("ETag")

                break
            except (OSError, http.client.HTTPException):
                close = getattr(self.opener, "close", None)

                if close is not None:
                    close()

                if attempt == self.retries:
                    raise

        if self.size < 22:
            raise ValueError("Remote object is too small to be a ZIP archive")

    def _check_destination(self, response) -> None:
        if response.url != self.url:
            raise ValueError("Unexpected archive redirect; inspect before downloading")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self.position + offset
        elif whence == io.SEEK_END:
            position = self.size + offset
        else:
            raise ValueError("Unknown seek origin")

        if not 0 <= position <= self.size:
            raise ValueError("Seek outside the remote object")

        self.position = position
        return position

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("Read from closed archive")

        remaining = self.size - self.position
        size = remaining if size < 0 else min(size, remaining)

        if size == 0:
            return b""

        start = self.position
        cache_offset = start - self._cache_start

        if 0 <= cache_offset and cache_offset + size <= len(self._cache_data):
            data = self._cache_data[cache_offset : cache_offset + size]
            self.position += size
            return data

        end = start + size - 1
        headers = {"Range": f"bytes={start}-{end}"}

        if self.etag:
            headers["If-Match"] = self.etag

        request = Request(self.url, headers=headers)
        data = b""

        for attempt in range(self.retries + 1):
            if size + 1 > self.budget_bytes - self.charged_bytes:
                raise ValueError("Remote ZIP transfer budget exceeded")

            # Reserve the full read before I/O, including failed partial transfers.
            self.charged_bytes += size + 1
            self.requests += 1

            try:
                with self.opener(request, timeout=self.timeout) as response:
                    self._check_destination(response)

                    if response.status != 206:
                        raise ValueError("Server ignored the bounded Range request")

                    content_range = response.headers.get("Content-Range", "")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                    expected = (start, end, self.size)

                    if not match or tuple(map(int, match.groups())) != expected:
                        raise ValueError("Server returned an inconsistent byte range")

                    data = response.read(size + 1)

                self.received_bytes += len(data)
                break
            except (OSError, http.client.HTTPException):
                self.failed_requests += 1
                close = getattr(self.opener, "close", None)

                if close is not None:
                    close()

                if attempt == self.retries:
                    raise

        if len(data) != size:
            raise ValueError("Remote range length differs from the requested range")

        self.position += size
        return data

    def prefetch(self, start: int, end: int) -> None:
        if not 0 <= start < end <= self.size or end - start > 32 * 1024**2:
            raise ValueError("Prefetch must be an in-bounds range of at most 32 MiB")

        previous_position = self.position
        self._cache_data = b""

        try:
            self.seek(start)
            data = self.read(end - start)
        finally:
            self.seek(previous_position)

        self._cache_start = start
        self._cache_data = data

    def close(self) -> None:
        opener = getattr(self, "opener", None)
        close = getattr(opener, "close", None)

        if close is not None:
            close()

        super().close()

    def receipt(self) -> dict:
        return {
            "url": self.url,
            "archive_bytes": self.size,
            "etag": self.etag,
            "received_bytes": self.received_bytes,
            "range_requests": self.requests,
            "failed_requests": self.failed_requests,
            "charged_bytes_including_failed_reads": self.charged_bytes,
            "transfer_budget_bytes": self.budget_bytes,
        }


def read_member(
    archive: zipfile.ZipFile,
    name: str,
    *,
    maximum_bytes: int = 32 * 1024**2,
) -> bytes:
    """Return one validated data member; never execute or extract archive paths."""
    path = PurePosixPath(name)

    if path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError("Unsafe archive member path")

    member = archive.getinfo(name)

    if member.is_dir() or not 0 <= member.file_size <= maximum_bytes:
        raise ValueError("Archive member is a directory or exceeds its size budget")

    if member.flag_bits & 1:
        raise ValueError("Encrypted archive members are unsupported")

    with archive.open(member) as stream:
        data = stream.read(maximum_bytes + 1)

    if len(data) != member.file_size:
        raise ValueError("Archive member length differs from its declared size")

    return data
