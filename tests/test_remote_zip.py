import io
import zipfile
from types import SimpleNamespace
from urllib.request import Request

import pytest

from oneshotscan.data.remote_zip import (
    RangeReader,
    UVDOC_BENCHMARK_URL,
    UVDOC_RAW_URL,
    UVDOC_TRAINING_URL,
    read_member,
    WARPDOC_URL,
    _HTTPSRangeOpener,
)


def test_https_range_transport_preserves_the_allowlisted_archive_query():
    calls = []
    opener = _HTTPSRangeOpener(WARPDOC_URL)
    response = SimpleNamespace()
    opener.connection = SimpleNamespace(
        request=lambda method, target, headers: calls.append((method, target, headers)),
        getresponse=lambda: response,
    )
    assert opener(Request(WARPDOC_URL, method="HEAD"), timeout=5) is response
    assert calls[0][1] == "/download?" + WARPDOC_URL.split("?", 1)[1]
    assert calls[0][2]["Accept-Encoding"] == "identity"


class Response(io.BytesIO):
    def __init__(self, data, *, status, headers, url=UVDOC_RAW_URL):
        super().__init__(data)
        self.url = url
        self.status = status
        self.headers = headers


def opener_for(data, *, ignore_range=False, url=UVDOC_RAW_URL):
    def open_request(request, timeout):
        assert request.full_url == url

        if request.get_method() == "HEAD":
            return Response(
                b"",
                status=200,
                headers={"Content-Length": str(len(data)), "ETag": '"1"'},
                url=url,
            )

        assert request.headers["If-match"] == '"1"'
        start, end = map(int, request.headers["Range"][6:].split("-"))
        return Response(
            data[start : end + 1],
            status=200 if ignore_range else 206,
            headers={"Content-Range": f"bytes {start}-{end}/{len(data)}"},
            url=url,
        )

    return open_request


def zip_bytes():
    stream = io.BytesIO()

    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("samples/label.json", '{"grid": [9, 7]}')
        archive.writestr("../unsafe.txt", "untrusted")

    return stream.getvalue()


def test_remote_zip_uses_bounded_ranges_and_reads_data_without_extraction():
    data = zip_bytes()

    with RangeReader(budget_bytes=4096, opener=opener_for(data)) as reader:
        with zipfile.ZipFile(reader) as archive:
            assert read_member(archive, "samples/label.json") == b'{"grid": [9, 7]}'

        assert 0 < reader.received_bytes <= 4096
        assert reader.requests > 0


def test_training_archive_uses_the_same_bounded_range_guards():
    data = zip_bytes()
    with RangeReader(
        url=UVDOC_TRAINING_URL,
        budget_bytes=4096,
        opener=opener_for(data, url=UVDOC_TRAINING_URL),
    ) as reader:
        with zipfile.ZipFile(reader) as archive:
            assert read_member(archive, "samples/label.json") == b'{"grid": [9, 7]}'
        assert reader.receipt()["url"] == UVDOC_TRAINING_URL
        assert reader.charged_bytes <= 4096


def test_remote_zip_rejects_ignored_ranges_and_excess_transfer():
    data = zip_bytes()

    with RangeReader(
        budget_bytes=1000, opener=opener_for(data, ignore_range=True)
    ) as reader:
        with pytest.raises(ValueError, match="ignored"):
            reader.read(22)

    with RangeReader(budget_bytes=20, opener=opener_for(data)) as reader:
        with pytest.raises(ValueError, match="budget"):
            reader.read(21)


def test_remote_member_size_and_paths_are_checked():
    with zipfile.ZipFile(io.BytesIO(zip_bytes())) as archive:
        with pytest.raises(ValueError, match="Unsafe"):
            read_member(archive, "../unsafe.txt")

        with pytest.raises(ValueError, match="size budget"):
            read_member(archive, "samples/label.json", maximum_bytes=2)


def test_remote_zip_retries_transport_failure_without_moving_position():
    data = zip_bytes()
    stable_opener = opener_for(data)
    failures = 0

    def flaky_opener(request, timeout):
        nonlocal failures

        if request.get_method() == "GET" and failures == 0:
            failures += 1
            raise TimeoutError("simulated interrupted response")

        return stable_opener(request, timeout)

    with RangeReader(budget_bytes=4096, opener=flaky_opener) as reader:
        assert reader.read(22) == data[:22]
        assert reader.tell() == 22
        assert reader.failed_requests == 1
        assert reader.requests == 2
        assert reader.charged_bytes == 46
        assert reader.received_bytes == 22


def test_failed_reads_are_charged_against_the_hard_transfer_budget():
    stable_opener = opener_for(zip_bytes())

    def failing_opener(request, timeout):
        if request.get_method() == "GET":
            raise TimeoutError("simulated interrupted response")

        return stable_opener(request, timeout)

    with RangeReader(budget_bytes=30, opener=failing_opener) as reader:
        with pytest.raises(ValueError, match="budget"):
            reader.read(22)

        assert reader.tell() == 0
        assert reader.requests == 1
        assert reader.charged_bytes == 23


def test_prefetch_is_bounded_and_serves_seeked_reads_without_more_network():
    data = zip_bytes()

    with RangeReader(budget_bytes=4096, opener=opener_for(data)) as reader:
        reader.seek(3)
        reader.prefetch(0, len(data))
        assert reader.tell() == 3
        assert reader.read(10) == data[3:13]
        reader.seek(len(data) - 12)
        assert reader.read(12) == data[-12:]
        assert reader.requests == 1

        with pytest.raises(ValueError, match="in-bounds"):
            reader.prefetch(0, len(data) + 1)


def test_official_benchmark_archive_uses_the_same_bounded_crc_checked_transport():
    data = zip_bytes()

    with RangeReader(
        budget_bytes=4096,
        url=UVDOC_BENCHMARK_URL,
        opener=opener_for(data, url=UVDOC_BENCHMARK_URL),
    ) as reader:
        with zipfile.ZipFile(reader) as archive:
            assert read_member(archive, "samples/label.json") == b'{"grid": [9, 7]}'

        assert reader.receipt()["url"] == UVDOC_BENCHMARK_URL
        assert reader.received_bytes <= reader.budget_bytes


def test_archive_destination_is_rejected_before_any_network_request():
    def forbidden_opener(request, timeout):
        raise AssertionError("Unsupported destinations must not reach the opener")

    with pytest.raises(ValueError, match="Unsupported UVDoc"):
        RangeReader(
            budget_bytes=4096,
            url="https://example.com/unrelated.zip",
            opener=forbidden_opener,
        )


def test_an_allowed_archive_cannot_redirect_to_a_different_archive():
    with pytest.raises(ValueError, match="redirect"):
        RangeReader(
            budget_bytes=4096,
            url=UVDOC_BENCHMARK_URL,
            opener=lambda request, timeout: Response(
                b"", status=200, headers={"Content-Length": "100"}
            ),
        )
