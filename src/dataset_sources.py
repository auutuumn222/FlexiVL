import io
import os
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.exceptions import HTTPError
from urllib3.util.retry import Retry

MS = "https://modelscope.cn"
HF = "https://huggingface.co"
TEXTVQA = "https://dl.fbaipublicfiles.com/textvqa"
RANGE_BUDGET = 96 * 2**20
RANGE_CHUNK = 4 * 2**20


def session():
    client = requests.Session()
    retries = Retry(total=2, connect=1, read=1, backoff_factor=0.5,
                    status_forcelist=(429, 500, 502, 503, 504))
    client.mount("https://", HTTPAdapter(max_retries=retries))
    return client


def fetch(client, url, **kwargs):
    try:
        response = client.get(url, timeout=(8, 30), **kwargs)
        response.raise_for_status()
        return response
    except requests.RequestException as exc:
        status = exc.response.status_code if exc.response is not None else None
        if exc.response is not None:
            exc.response.close()
        if status in (401, 403):
            raise PermissionError(f"HTTP {status}，请检查仓库授权或 CDN 下载限制：{url}") from None
        raise OSError(f"{type(exc).__name__} {status or ''}：{url}") from None


def ms_files(client, repo, page=1, page_size=100):
    url = f"{MS}/api/v1/datasets/{repo}/repo/tree"
    body = fetch(client, url, params={
        "Revision": "master", "Recursive": "true",
        "PageNumber": page, "PageSize": page_size,
    }).json()
    if body.get("Code") != 200:
        raise RuntimeError(f"{repo}：{body.get('Code')} {body.get('Message')}")
    return {f["Path"]: f["Size"] for f in body["Data"]["Files"] if f["Type"] == "blob"}


def ms_url(repo, path):
    return f"{MS}/datasets/{repo}/resolve/master/{quote(path, safe='/')}"


def read_small(client, url, limit):
    with fetch(client, url, stream=True) as response:
        data = bytearray()
        for chunk in response.iter_content(64 * 1024):
            data.extend(chunk)
            if len(data) > limit:
                raise ValueError(f"超出 {limit} 字节下载上限：{url}")
    return bytes(data)


class RangeFile(io.RawIOBase):
    """Read Parquet columns by byte range with a cap on transferred bytes."""

    def __init__(self, client, url, size, budget=RANGE_BUDGET):
        super().__init__()
        self.client = client
        self.url = url
        self.name = url
        self.size = size
        self.position = 0
        self.transferred = 0
        self.budget = budget

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        origin = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.size}[whence]
        position = origin + offset
        if position < 0:
            raise OSError("无效的文件偏移")
        self.position = position
        return self.position

    def read_range(self, start, end):
        interval = f"bytes {start}-{end - 1}/{self.size}"
        for attempt in range(3):
            try:
                with fetch(self.client, self.url, stream=True, headers={
                    "Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity",
                }) as response:
                    if response.status_code != 206 or response.headers.get("Content-Range") != interval:
                        raise OSError("数据源未按请求返回 HTTP Range")
                    data = response.raw.read(end - start)
                if len(data) != end - start:
                    raise OSError(f"HTTP Range 数据不完整（{len(data):,}/{end - start:,} 字节）")
                return data
            except PermissionError:
                raise
            except (HTTPError, OSError):
                if attempt == 2:
                    raise

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.position + size)
        length = max(end - self.position, 0)
        if not length:
            return b""
        if self.transferred + length > self.budget:
            raise OSError(f"Parquet 分块读取超出 {self.budget // 2**20} MiB 上限")
        if length <= RANGE_CHUNK:
            data = self.read_range(self.position, end)
        else:
            ranges = [(start, min(start + RANGE_CHUNK, end))
                      for start in range(self.position, end, RANGE_CHUNK)]
            # Use independent HTTP sessions across threads.
            def download(bounds):
                with session() as part_client:
                    part = RangeFile(part_client, self.url, self.size)
                    return part.read_range(*bounds)

            with ThreadPoolExecutor(max_workers=8) as pool:
                data = b"".join(pool.map(download, ranges))
        self.position = end
        self.transferred += length
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def parquet_rows(client, url, size):
    import pyarrow.parquet as pq

    with RangeFile(client, url, size) as remote:
        parquet = pq.ParquetFile(remote)
        print(f"{url} | {size:,} bytes | {parquet.schema_arrow.names}", flush=True)
        for batch in parquet.iter_batches(batch_size=32, use_threads=False):
            yield from batch.to_pylist()


def hf_parquet(client, repo, split, *, shard=0):
    url = f"https://datasets-server.huggingface.co/parquet?dataset={quote(repo, safe='')}"
    body = fetch(client, url).json()
    files = [item for item in body["parquet_files"]
             if item["split"] in (split, "val" if split == "validation" else split)]
    if not 0 <= shard < len(files):
        raise RuntimeError(f"{repo} 缺少可用的 {split} Parquet；可检查原始仓库和发布方下载页。")
    item = files[shard]
    return item["url"], item["size"], item["split"]


def image_path(path):
    name = path.replace("\\", "/").rsplit("/", 1)[-1]
    if not re.fullmatch(r"[0-9a-fA-F]+\.jpg", name):
        raise ValueError(f"无效的 TextVQA 图片名：{name}")
    return "train_images/" + name
