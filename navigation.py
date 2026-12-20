"""URL policy and connection-time enforcement for Chromium's network traffic."""

import asyncio
import ipaddress
import re
import socket
from contextlib import suppress
from urllib.parse import unquote_plus, urljoin, urlsplit, urlunsplit
from urllib.request import getproxies

import tldextract

_suffix = tldextract.TLDExtract(
    suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True
)
_label = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z")
_tracking = {
    "fbclid",
    "gclid",
    "dclid",
    "msclkid",
    "mc_cid",
    "mc_eid",
    "igshid",
    "ref_src",
    "ref_url",
    "referrer",
    "_ga",
    "_gl",
}


def _discovery_query(query: str) -> str:
    fields = [
        (unquote_plus(raw.partition("=")[0]).casefold(), raw)
        for raw in query.split("&")
    ]
    # A source parameter can select content. Drop it only when explicitly paired
    # with navigation-entry attribution under the same namespace.
    values = {
        key: unquote_plus(raw.partition("=")[2]).casefold() for key, raw in fields
    }
    referral_keys = set()
    for key, value in values.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*_entrypoint", key) or value not in {
            "sidebar",
            "home_card",
            "header",
            "footer",
            "menu",
            "navigation",
            "nav",
        }:
            continue
        source = key.removesuffix("entrypoint") + "source"
        if values.get(source, "").startswith("/") and not values[source].startswith(
            "//"
        ):
            referral_keys.update((key, source))
    return "&".join(
        raw
        for key, raw in fields
        if key not in _tracking | referral_keys and not key.startswith("utm_")
    )


class UnsafeDestination(ValueError):
    pass


def registered_domain(host: str) -> str:
    return _suffix(host).top_domain_under_public_suffix


def normalize_url(value: str, base: str = "", *, strip_tracking: bool = True) -> str:
    if not value or re.search(r"[\x00-\x20\x7f\\]|%(?![\da-fA-F]{2})", value):
        raise UnsafeDestination("Malformed URL")
    # urljoin can repair malformed https:/path references that Chromium parses differently.
    reference = urlsplit(value)
    if (reference.scheme or value.startswith("//")) and not reference.netloc:
        raise UnsafeDestination("URL has no valid authority")
    parts = urlsplit(urljoin(base, value))
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or "@" in parts.netloc
    ):
        raise UnsafeDestination("Only HTTP(S) URLs without userinfo are accepted")
    default_port = 443 if parts.scheme == "https" else 80
    if parts.port not in {None, default_port} or parts.netloc.endswith(":"):
        raise UnsafeDestination("URL uses an unsupported port")
    host = parts.hostname.removesuffix(".").encode("idna").decode("ascii").lower()
    if len(host) > 253 or any(not _label.fullmatch(label) for label in host.split(".")):
        raise UnsafeDestination("Invalid hostname")
    if host.split(".")[-1].isdigit() or not registered_domain(host):
        raise UnsafeDestination("A public, registrable DNS hostname is required")
    query = parts.query
    if strip_tracking:
        query = _discovery_query(query)
    return urlunsplit((parts.scheme, host, parts.path or "/", query, ""))


def first_party(url: str, domain: str) -> bool:
    try:
        host = urlsplit(normalize_url(url)).hostname
        return host is not None and registered_domain(host) == domain
    except (UnicodeError, ValueError):
        return False


def redirect_target(source: str, location: str, domain: str) -> str:
    try:
        target = normalize_url(location.strip(), source, strip_tracking=False)
    except (UnicodeError, ValueError) as exc:
        raise UnsafeDestination("Redirect used a malformed or unsupported URL") from exc
    if not first_party(target, domain):
        raise UnsafeDestination("Redirect left the first-party domain")
    return target


def _public_ip(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if not ip.is_global or ip.is_multicast or ip.is_reserved or ip.is_loopback:
        return False
    if ip.version == 6:
        # Limit IPv6 to global unicast and exclude special-purpose/transition space.
        return (
            ip in ipaddress.ip_network("2000::/3")
            and ip not in ipaddress.ip_network("2001::/23")
            and ip not in ipaddress.ip_network("2002::/16")
        )
    return True


async def connect_public(host: str, port: int, domain: str) -> socket.socket:
    scheme = {80: "http", 443: "https"}.get(port)
    if not scheme or not first_party(f"{scheme}://{host}/", domain):
        raise UnsafeDestination("Connection left the permitted first-party network")
    # CONNECT supplies a bare hostname, so URL syntax is invalid in this field.
    if len(host) > 254 or any(
        not _label.fullmatch(s) for s in host.lower().rstrip(".").split(".")
    ):
        raise UnsafeDestination("Invalid proxy hostname")
    loop = asyncio.get_running_loop()
    records = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    if not records or any(not _public_ip(record[4][0]) for record in records):
        raise UnsafeDestination("Hostname resolved to a non-public address")
    for family, socktype, proto, _, address in records:
        connection = socket.socket(family, socktype, proto)
        connection.setblocking(False)
        try:
            async with asyncio.timeout(5):
                await loop.sock_connect(connection, address)
                return connection
        except (OSError, TimeoutError):
            connection.close()
        except BaseException:
            connection.close()
            raise
    raise OSError("Unable to connect to a validated public address")


async def _read_exact(loop, connection: socket.socket, size: int) -> bytes:
    value = bytearray()
    while len(value) < size:
        chunk = await loop.sock_recv(connection, size - len(value))
        if not chunk:
            raise OSError("SOCKS client disconnected during handshake")
        value.extend(chunk)
    return bytes(value)


async def _relay(source: socket.socket, destination: socket.socket) -> None:
    loop = asyncio.get_running_loop()
    with suppress(OSError):
        while chunk := await loop.sock_recv(source, 64 * 1024):
            await loop.sock_sendall(destination, chunk)
    with suppress(OSError):
        destination.shutdown(socket.SHUT_WR)


class FirstPartyProxy:
    """A per-context loopback SOCKS5 listener with public-IP pinned connections."""

    def __init__(self, domain: str) -> None:
        self.domain = domain
        self.clients: dict[asyncio.Task, socket.socket] = {}
        self.denied: dict[str, str] = {}

    async def __aenter__(self) -> dict[str, str]:
        proxies = getproxies()
        if any(proxies.get(name) for name in ("http", "https", "all")):
            raise OSError(
                "Configured upstream proxy prevents direct, DNS-pinned crawling"
            )
        self.server = socket.socket()
        try:
            self.server.bind(("127.0.0.1", 0))
            self.server.listen()
            self.server.setblocking(False)
        except OSError:
            self.server.close()
            raise
        self.listener = asyncio.create_task(self._accept())
        port = self.server.getsockname()[1]
        return {"server": f"socks5://127.0.0.1:{port}", "bypass": "<-loopback>"}

    async def __aexit__(self, *_exc) -> None:
        self.listener.cancel()
        await asyncio.gather(self.listener, return_exceptions=True)
        self.server.close()
        clients = tuple(self.clients.items())
        for task, _ in clients:
            task.cancel()
        await asyncio.gather(*(task for task, _ in clients), return_exceptions=True)
        for _, connection in clients:
            connection.close()

    async def _accept(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            connection, _ = await loop.sock_accept(self.server)
            if len(self.clients) >= 64:
                connection.close()
                continue
            task = asyncio.create_task(self._handle(connection))
            self.clients[task] = connection
            task.add_done_callback(self._closed)

    def _closed(self, task: asyncio.Task) -> None:
        self.clients.pop(task).close()

    async def _handle(self, connection: socket.socket) -> None:
        # Raw sockets avoid the Windows asyncio transport shutdown callback on peer reset.
        loop = asyncio.get_running_loop()
        upstream = None
        host = ""
        reply = b"\x05\x00\x00\x01" + bytes(6)
        try:
            async with asyncio.timeout(10):
                version, count = await _read_exact(loop, connection, 2)
                methods = await _read_exact(loop, connection, count)
                if version != 5 or 0 not in methods:
                    return
                await loop.sock_sendall(connection, b"\x05\x00")
                if await _read_exact(loop, connection, 4) != b"\x05\x01\x00\x03":
                    raise UnsafeDestination(
                        "Only SOCKS5 DNS CONNECT requests are accepted"
                    )
                size = (await _read_exact(loop, connection, 1))[0]
                host = (await _read_exact(loop, connection, size)).decode("ascii")
                port = int.from_bytes(await _read_exact(loop, connection, 2), "big")
                upstream = await connect_public(host, port, self.domain)
                await loop.sock_sendall(connection, reply)
            async with asyncio.TaskGroup() as relay:
                relay.create_task(_relay(connection, upstream))
                relay.create_task(_relay(upstream, connection))
        except UnsafeDestination as exc:
            if host and len(self.denied) < 128:
                self.denied[host.lower().removesuffix(".")] = str(exc)
            with suppress(OSError):
                await loop.sock_sendall(connection, b"\x05\x02" + reply[2:])
        except (UnicodeError, OSError, TimeoutError):
            if upstream is None:
                with suppress(OSError):
                    await loop.sock_sendall(connection, b"\x05\x04" + reply[2:])
        finally:
            if upstream is not None:
                upstream.close()
