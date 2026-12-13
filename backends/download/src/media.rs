//! The media a video request names by an `http(s)` URL, fetched under the deployment's media
//! policy (`media_config`, [`MediaFetch`]) into a sealed memory file.
//!
//! These rules hold for the URL and for every redirect hop:
//!
//! - Only `http` and `https` are requested, a redirect never goes from `https` to `http`, and a
//!   fetch follows at most `max_redirects` redirects.
//! - Unless `allow_private` is set, every destination address is public. A
//!   literal address in a URL is checked before it is requested; a host name is checked inside
//!   the client's resolver, and the client connects only to the addresses that resolver returned,
//!   so a host cannot pass the check with one DNS answer and connect with another. A host with
//!   any address that is not public is refused whole.
//! - The whole fetch, its redirects and its body included, completes within `timeout`, and each
//!   connection within `connect_timeout`.
//! - Proxy settings of the environment are ignored: a proxy resolves the host itself, past the
//!   address check.
//! - The body holds at most `max_bytes`: a declared `Content-Length` past it fails before the
//!   body is read, and the bytes read are counted whatever the headers declare.
//!
//! A refusal names the URL's own terms (its scheme, a status, a limit) and never a redirect's
//! target or an address, which may belong to a network the client cannot otherwise observe.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write as _;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::os::fd::OwnedFd;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use reqwest::header::{ACCEPT, LOCATION};
use reqwest::{StatusCode, Url};
use service::download::{HEARTBEAT, MediaFetch, SILENCE};

use crate::Progress;

/// Longest idle gap allowed while waiting for response headers or the next body chunk.
///
/// Bounded below [`SILENCE`] by one [`HEARTBEAT`] tick so `hlse-download` reports a stalled origin
/// cleanly and stays alive instead of being killed by the supervisor's silence detector when
/// `fetch.timeout > SILENCE`.
const MAX_IDLE_READ: Duration = SILENCE.saturating_sub(HEARTBEAT);

const _: () =
    assert!(MAX_IDLE_READ.as_nanos() > 0 && MAX_IDLE_READ.as_nanos() < SILENCE.as_nanos());

/// Key identifying a reusable HTTP client configuration: `(allow_private, connect_timeout, idle_timeout)`.
type ClientKey = (bool, Duration, Duration);

/// Stateful HTTP client pool for bounded `http(s)` media fetches, owned by [`crate::Service`].
///
/// Reuses successful `reqwest::Client` instances (TLS sessions and connection pools) across
/// requests with matching policy and timeouts, without caching client construction failures.
pub struct Client {
    clients: Mutex<BTreeMap<ClientKey, reqwest::Client>>,
    idle_timeout: Duration,
    #[cfg(test)]
    dns_override: Option<TestDns>,
}

impl Default for Client {
    fn default() -> Self {
        Self::new()
    }
}

impl Client {
    /// Creates a media fetch client using the system resolver and [`MAX_IDLE_READ`].
    pub fn new() -> Self {
        Self {
            clients: Mutex::new(BTreeMap::new()),
            idle_timeout: MAX_IDLE_READ,
            #[cfg(test)]
            dns_override: None,
        }
    }

    #[cfg(test)]
    fn with_idle_timeout(idle_timeout: Duration) -> Self {
        Self {
            clients: Mutex::new(BTreeMap::new()),
            idle_timeout,
            dns_override: None,
        }
    }

    #[cfg(test)]
    fn with_dns(dns_override: TestDns) -> Self {
        Self {
            clients: Mutex::new(BTreeMap::new()),
            idle_timeout: MAX_IDLE_READ,
            dns_override: Some(dns_override),
        }
    }

    fn http_client(
        &self,
        allow_private: bool,
        connect_timeout: Duration,
    ) -> Result<reqwest::Client, String> {
        let key = (allow_private, connect_timeout, self.idle_timeout);
        if let Some(client) = service::lock(&self.clients).get(&key).cloned() {
            return Ok(client);
        }
        let resolver = Resolver {
            allow_private,
            #[cfg(test)]
            dns_override: self.dns_override.clone(),
        };
        let client = reqwest::Client::builder()
            // Redirects are followed here, so that each hop is checked before it is requested.
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .connect_timeout(connect_timeout)
            .read_timeout(self.idle_timeout)
            .dns_resolver(Arc::new(resolver))
            .user_agent(crate::USER_AGENT)
            .build()
            .map_err(|error| format!("the HTTP client could not start: {error}"))?;
        service::lock(&self.clients).insert(key, client.clone());
        Ok(client)
    }

    /// Fetches the medium `fetch` names, optionally advancing `progress` as redirects and body
    /// chunks arrive.
    ///
    /// # Errors
    ///
    /// The refusal of the URL, as the module states the rules: a message for the client.
    pub(crate) async fn fetch(
        &self,
        fetch: &MediaFetch,
        progress: Option<&Progress>,
    ) -> Result<Fetched, String> {
        let url =
            Url::parse(&fetch.url).map_err(|error| format!("the URL does not parse: {error}"))?;
        check_destination(&url, fetch.allow_private, false)?;

        let client = self.http_client(fetch.allow_private, fetch.connect_timeout)?;

        tokio::time::timeout(fetch.timeout, self.download(&client, url, fetch, progress))
            .await
            .map_err(|_| {
                format!(
                    "the URL's fetch did not complete within {} ms",
                    fetch.timeout.as_millis()
                )
            })?
    }

    /// Requests `url`, which the caller checked, following checked redirects, and reads the final
    /// body into a sealed memory file.
    async fn download(
        &self,
        client: &reqwest::Client,
        mut url: Url,
        fetch: &MediaFetch,
        progress: Option<&Progress>,
    ) -> Result<Fetched, String> {
        let mut redirects = 0;
        loop {
            let redirected = redirects > 0;
            let mut response = client
                .get(url.clone())
                .header(ACCEPT, "*/*")
                .send()
                .await
                .map_err(|error| transport_error(&error, redirected, self.idle_timeout))?;
            if let Some(progress) = progress {
                progress.advance(1);
            }

            let status = response.status();
            if is_redirect(status) {
                if redirects == fetch.max_redirects {
                    return Err(format!(
                        "the URL redirects more than {} times",
                        fetch.max_redirects
                    ));
                }
                url = redirect_target(&url, response.headers().get(LOCATION), fetch.allow_private)?;
                redirects += 1;
                continue;
            }
            if !status.is_success() {
                return Err(format!("the URL returned HTTP status {}", status.as_u16()));
            }

            let too_large = || format!("the medium exceeds {} bytes", fetch.max_bytes);
            // `content_length` is the length the framing delivers; a chunked body states none and
            // is bounded by the count below alone.
            if response
                .content_length()
                .is_some_and(|length| length > fetch.max_bytes)
            {
                return Err(too_large());
            }
            let mut file = memory_file().map_err(|error| format!("a memory file: {error}"))?;
            let mut bytes = 0_u64;
            while let Some(chunk) = response
                .chunk()
                .await
                .map_err(|error| transport_error(&error, redirected, self.idle_timeout))?
            {
                bytes = bytes.saturating_add(chunk.len() as u64);
                if bytes > fetch.max_bytes {
                    return Err(too_large());
                }
                file.write_all(&chunk)
                    .map_err(|error| format!("writing the medium: {error}"))?;
                if let Some(progress) = progress {
                    progress.advance(chunk.len() as u64);
                }
            }
            if bytes == 0 {
                return Err("the medium is empty".to_owned());
            }
            seal(&file).map_err(|error| format!("sealing the medium: {error}"))?;
            return Ok(Fetched {
                file: file.into(),
                bytes,
            });
        }
    }
}

/// A fetched medium: the sealed memory file that holds it and its length.
#[derive(Debug)]
pub struct Fetched {
    pub file: OwnedFd,
    pub bytes: u64,
}

/// Resolves and validates a redirect's `Location` header against `current`, refusing invalid
/// targets, non-public literals (unless `allow_private`), and `https -> http` downgrades.
fn redirect_target(
    current: &Url,
    location: Option<&reqwest::header::HeaderValue>,
    allow_private: bool,
) -> Result<Url, String> {
    // A relative `Location` resolves against the URL that returned it.
    let target = location
        .and_then(|value| value.to_str().ok())
        .and_then(|location| current.join(location).ok())
        .ok_or("the URL returned a redirect without a valid Location")?;
    check_destination(&target, allow_private, true)?;
    if current.scheme() == "https" && target.scheme() == "http" {
        return Err("the URL redirects from https to http".to_owned());
    }
    Ok(target)
}

/// Checks a URL about to be requested: its scheme and, unless `allow_private`, its host when it
/// is a literal address. A host name is the resolver's to check ([`Resolver`]).
fn check_destination(url: &Url, allow_private: bool, redirected: bool) -> Result<(), String> {
    if !matches!(url.scheme(), "http" | "https") {
        return Err(if redirected {
            "the URL redirects to a scheme other than http or https".to_owned()
        } else {
            "the URL's scheme is neither http nor https".to_owned()
        });
    }
    let host = url.host_str().ok_or("the URL names no host")?;
    if allow_private {
        return Ok(());
    }
    // A literal IPv6 host is bracketed in the URL.
    let literal = host.trim_start_matches('[').trim_end_matches(']');
    match literal.parse::<IpAddr>() {
        Ok(address) if !is_public(address) => Err(non_public(redirected)),
        _ => Ok(()),
    }
}

/// The refusal of a destination that is not public, for the URL or for a redirect.
fn non_public(redirected: bool) -> String {
    if redirected {
        "the URL redirects to an address that is not public".to_owned()
    } else {
        "the URL's host is an address that is not public".to_owned()
    }
}

/// Whether `status` is a redirect the fetch follows with a GET.
fn is_redirect(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::MOVED_PERMANENTLY
            | StatusCode::FOUND
            | StatusCode::SEE_OTHER
            | StatusCode::TEMPORARY_REDIRECT
            | StatusCode::PERMANENT_REDIRECT
    )
}

/// The refusal a client error stands for, without the URL it requested: the resolver's refusal
/// of a host that is not public, or the innermost cause ("Connection refused", a certificate
/// error), which names no URL or address.
fn transport_error(error: &reqwest::Error, redirected: bool, idle_timeout: Duration) -> String {
    let mut cause: &(dyn std::error::Error + 'static) = error;
    loop {
        if cause.is::<NonPublicHost>() {
            return if redirected {
                "the URL redirects to a host that resolves to an address that is not public"
                    .to_owned()
            } else {
                "the URL's host resolves to an address that is not public".to_owned()
            };
        }
        match cause.source() {
            Some(next) => cause = next,
            None => break,
        }
    }
    if error.is_timeout() {
        return if error.is_connect() {
            "the URL's connection timed out".to_owned()
        } else {
            format!(
                "the URL stopped sending data for {} ms",
                idle_timeout.as_millis()
            )
        };
    }
    format!("the URL could not be fetched: {cause}")
}

#[cfg(test)]
type DnsLookup = Arc<dyn Fn(&str) -> Vec<IpAddr> + Send + Sync>;

#[cfg(test)]
#[derive(Clone)]
struct TestDns {
    /// Maps a hostname to the IP addresses DNS "returned" (checked by `is_public`).
    lookup: DnsLookup,
    /// Routes a simulated public IP to a loopback address *after* `is_public` has accepted it.
    route_public: IpAddr,
}

/// The client's resolver under the public-only policy: the client connects to exactly the
/// addresses it returns, so the check and the connection share one resolution.
struct Resolver {
    allow_private: bool,
    #[cfg(test)]
    dns_override: Option<TestDns>,
}

/// The resolver's refusal of a host, which [`transport_error`] finds in the client's error.
#[derive(Debug, thiserror::Error)]
#[error("the host resolves to an address that is not public")]
struct NonPublicHost;

impl reqwest::dns::Resolve for Resolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let allow_private = self.allow_private;
        #[cfg(test)]
        let dns_override = self.dns_override.clone();
        Box::pin(async move {
            #[cfg(test)]
            if let Some(test_dns) = dns_override {
                let ips = (test_dns.lookup)(name.as_str());
                if !allow_private && ips.iter().any(|ip| !is_public(*ip)) {
                    return Err(Box::new(NonPublicHost) as Box<dyn std::error::Error + Send + Sync>);
                }
                let routed: Vec<SocketAddr> = ips
                    .into_iter()
                    .map(|ip| {
                        let connect_ip = if is_public(ip) {
                            test_dns.route_public
                        } else {
                            ip
                        };
                        SocketAddr::new(connect_ip, 0)
                    })
                    .collect();
                return Ok(Box::new(routed.into_iter()) as reqwest::dns::Addrs);
            }
            // The client replaces the port of every address returned.
            let addresses: Vec<SocketAddr> =
                tokio::net::lookup_host((name.as_str(), 0)).await?.collect();
            if !allow_private && addresses.iter().any(|address| !is_public(address.ip())) {
                return Err(Box::new(NonPublicHost) as Box<dyn std::error::Error + Send + Sync>);
            }
            Ok(Box::new(addresses.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

/// Whether a fetch may connect to `address` under the public-only policy.
///
/// A public address is a unicast address of the space IANA allocates for global use, in no block
/// of IANA's IPv4 and IPv6 Special-Purpose Address Registries: that refuses "this network",
/// private use, shared address space (which holds the 100.100.100.200 cloud metadata service),
/// loopback, link-local (169.254.169.254 and 169.254.170.2), IETF protocol assignments,
/// documentation, benchmarking, the AS112 and AMT blocks, reserved space, broadcast and
/// multicast; an IPv6 address must also lie in `2000::/3`, IANA's global unicast space, which
/// leaves out unique-local (`fd00:ec2::254`), link-local and the deprecated forms. IPv6 forms that
/// carry an IPv4 destination (IPv4-mapped, IPv4-translated, the well-known NAT64 prefix and
/// 6to4) are judged by that IPv4 address, which a connection to them reaches.
pub(crate) fn is_public(address: IpAddr) -> bool {
    match address {
        IpAddr::V4(address) => is_public_v4(address),
        IpAddr::V6(address) => match embedded_v4(address) {
            Some(carried) => is_public_v4(carried),
            None => {
                in_v6(address, Ipv6Addr::new(0x2000, 0, 0, 0, 0, 0, 0, 0), 3)
                    && !SPECIAL_V6
                        .iter()
                        .any(|&(network, prefix)| in_v6(address, network, prefix))
            }
        },
    }
}

/// The blocks of IANA's IPv4 Special-Purpose Address Registry, with `224.0.0.0/4` (multicast,
/// not unicast), as `(network, prefix length)`.
const SPECIAL_V4: [(Ipv4Addr, u32); 18] = [
    (Ipv4Addr::new(0, 0, 0, 0), 8),
    (Ipv4Addr::new(10, 0, 0, 0), 8),
    (Ipv4Addr::new(100, 64, 0, 0), 10),
    (Ipv4Addr::new(127, 0, 0, 0), 8),
    (Ipv4Addr::new(169, 254, 0, 0), 16),
    (Ipv4Addr::new(172, 16, 0, 0), 12),
    (Ipv4Addr::new(192, 0, 0, 0), 24),
    (Ipv4Addr::new(192, 0, 2, 0), 24),
    (Ipv4Addr::new(192, 31, 196, 0), 24),
    (Ipv4Addr::new(192, 52, 193, 0), 24),
    (Ipv4Addr::new(192, 88, 99, 0), 24),
    (Ipv4Addr::new(192, 168, 0, 0), 16),
    (Ipv4Addr::new(192, 175, 48, 0), 24),
    (Ipv4Addr::new(198, 18, 0, 0), 15),
    (Ipv4Addr::new(198, 51, 100, 0), 24),
    (Ipv4Addr::new(203, 0, 113, 0), 24),
    (Ipv4Addr::new(224, 0, 0, 0), 4),
    // Reserved for future use; also covers the limited broadcast address 255.255.255.255/32.
    (Ipv4Addr::new(240, 0, 0, 0), 4),
];

/// The blocks of IANA's IPv6 Special-Purpose Address Registry inside `2000::/3`; the rest of the
/// registry lies outside the global unicast space, which [`is_public`] requires anyway.
const SPECIAL_V6: [(Ipv6Addr, u32); 4] = [
    // IETF protocol assignments: Teredo, benchmarking, ORCHID and documentation among them.
    (Ipv6Addr::new(0x2001, 0, 0, 0, 0, 0, 0, 0), 23),
    (Ipv6Addr::new(0x2001, 0x0db8, 0, 0, 0, 0, 0, 0), 32),
    // Direct delegation AS112 service.
    (Ipv6Addr::new(0x2620, 0x004f, 0x8000, 0, 0, 0, 0, 0), 48),
    // Documentation.
    (Ipv6Addr::new(0x3fff, 0, 0, 0, 0, 0, 0, 0), 20),
];

/// Whether an IPv4 address is a unicast address in no special-purpose block.
fn is_public_v4(address: Ipv4Addr) -> bool {
    let bits = u32::from(address);
    !SPECIAL_V4.iter().any(|&(network, prefix)| {
        let mask = u32::MAX.checked_shl(32 - prefix).unwrap_or(0);
        bits & mask == u32::from(network) & mask
    })
}

/// Whether `address` lies in `network/prefix`.
fn in_v6(address: Ipv6Addr, network: Ipv6Addr, prefix: u32) -> bool {
    let mask = u128::MAX.checked_shl(128 - prefix).unwrap_or(0);
    u128::from(address) & mask == u128::from(network) & mask
}

/// The IPv4 destination an IPv6 address carries: IPv4-mapped (`::ffff:0:0/96`),
/// IPv4-translated (`::ffff:0:0:0/96`) and well-known NAT64 (`64:ff9b::/96`) in their low 32
/// bits, 6to4 (`2002::/16`) in the 32 bits after its prefix.
fn embedded_v4(address: Ipv6Addr) -> Option<Ipv4Addr> {
    const MAPPED: u128 = 0xffff;
    const TRANSLATED: u128 = 0xffff_0000;
    const NAT64: u128 = 0x0064_ff9b_0000_0000_0000_0000;

    let bits = u128::from(address);
    if matches!(bits >> 32, MAPPED | TRANSLATED | NAT64) {
        return Some(Ipv4Addr::from(bits as u32));
    }
    if bits >> 112 == 0x2002 {
        return Some(Ipv4Addr::from((bits >> 80) as u32));
    }
    None
}

/// A new anonymous memory file that may be sealed.
fn memory_file() -> std::io::Result<File> {
    service::shm::anonymous(c"hlse-media", None)
}

/// Seals `file` against writes, size changes and further seals, as a medium that crosses a
/// process boundary must be before its reader maps it (`proto::MappedMedia::map`).
fn seal(file: &File) -> std::io::Result<()> {
    service::shm::seal(file)
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead as _, BufReader, Read as _};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use super::*;

    /// A medium's fetch of `url` under the default limits, private destinations allowed or not.
    fn fetch_of(url: &str, allow_private: bool) -> MediaFetch {
        MediaFetch {
            url: url.to_owned(),
            allow_private,
            timeout: Duration::from_secs(10),
            connect_timeout: Duration::from_secs(5),
            max_redirects: 3,
            max_bytes: 1 << 20,
        }
    }

    /// An HTTP/1.1 origin on a loopback port of this host: `respond` answers each request by its
    /// path with a whole response. Returns its address and the count of connections it took.
    fn origin(
        respond: impl Fn(&str) -> Vec<u8> + Send + Sync + 'static,
    ) -> (SocketAddr, Arc<AtomicUsize>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let connections = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&connections);
        let respond = Arc::new(respond);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else {
                    return;
                };
                counted.fetch_add(1, Ordering::SeqCst);
                let respond = Arc::clone(&respond);
                std::thread::spawn(move || serve(stream, &*respond));
            }
        });
        (address, connections)
    }

    /// Answers the one request `stream` carries with `respond`'s response to its path.
    fn serve(mut stream: TcpStream, respond: &dyn Fn(&str) -> Vec<u8>) {
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let path = line.split(' ').nth(1).unwrap_or("/").to_owned();
        // The head ends at its blank line; a GET has no body.
        loop {
            let mut header = String::new();
            if reader.read_line(&mut header).unwrap() == 0 || header == "\r\n" {
                break;
            }
        }
        let _ = stream.write_all(&respond(&path));
    }

    /// A `200 OK` whose body is `body`.
    fn ok(body: &[u8]) -> Vec<u8> {
        let mut response = format!(
            "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        response.extend_from_slice(body);
        response
    }

    /// A `302 Found` to `location`.
    fn redirect(location: &str) -> Vec<u8> {
        format!(
            "HTTP/1.1 302 Found\r\nlocation: {location}\r\ncontent-length: 0\r\n\
             connection: close\r\n\r\n"
        )
        .into_bytes()
    }

    /// The bytes of a fetched medium's memory file, read from its start: the fetch leaves the
    /// file's offset at its end.
    fn read(fetched: Fetched) -> Vec<u8> {
        use std::io::{Seek as _, SeekFrom};

        let mut file = File::from(fetched.file);
        file.seek(SeekFrom::Start(0)).unwrap();
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes.len() as u64, fetched.bytes);
        bytes
    }

    /// Loopback, private, shared, link-local, unique-local, documentation, multicast and the
    /// IPv6 forms that carry such an IPv4 address are not public; global unicast addresses, and
    /// IPv6 forms that carry one, are.
    #[test]
    fn only_global_unicast_addresses_are_public() {
        for refused in [
            "0.0.0.0",
            "127.0.0.1",
            "10.0.0.1",
            "172.16.5.4",
            "192.168.1.1",
            "100.100.100.200",
            "169.254.169.254",
            "169.254.170.2",
            "192.0.2.1",
            "198.18.0.1",
            "224.0.0.1",
            "255.255.255.255",
            "::",
            "::1",
            "fe80::1",
            "fd00:ec2::254",
            "2001:db8::1",
            "3fff::1",
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
            "64:ff9b::a9fe:a9fe",
            "2002:7f00:1::",
        ] {
            assert!(
                !is_public(refused.parse().unwrap()),
                "{refused} is not public"
            );
        }
        for allowed in [
            "1.1.1.1",
            "8.8.8.8",
            "2606:4700:4700::1111",
            "::ffff:8.8.8.8",
            "2002:808:808::",
        ] {
            assert!(is_public(allowed.parse().unwrap()), "{allowed} is public");
        }
    }

    /// An `http` medium is fetched whole into a sealed memory file.
    #[tokio::test]
    async fn an_http_medium_is_fetched_into_a_sealed_file() {
        let client = Client::new();
        let (address, _) = origin(|_| ok(b"a keyframe"));
        let fetched = client
            .fetch(
                &fetch_of(&format!("http://{address}/still.png"), true),
                None,
            )
            .await
            .unwrap();
        assert_eq!(read(fetched), b"a keyframe");
    }

    /// Without `allow_private`, a URL whose host is a loopback address, or a name resolving to
    /// one, is refused before any connection is made.
    #[tokio::test]
    async fn a_private_destination_is_refused_without_a_connection() {
        let client = Client::new();
        let (address, connections) = origin(|_| ok(b"secret"));
        let literal = client
            .fetch(&fetch_of(&format!("http://{address}/a"), false), None)
            .await;
        assert!(
            literal.as_ref().unwrap_err().contains("not public"),
            "{literal:?}"
        );
        let named = client
            .fetch(
                &fetch_of(&format!("http://localhost:{}/a", address.port()), false),
                None,
            )
            .await;
        assert!(
            named.as_ref().unwrap_err().contains("not public"),
            "{named:?}"
        );
        assert_eq!(connections.load(Ordering::SeqCst), 0);
    }

    /// Without `allow_private`, a public first hop redirecting to a literal private address, a
    /// hostname resolving to a private address, or a hostname with any private address in its
    /// answer is refused with zero connections to the private origin.
    #[tokio::test]
    async fn public_hop_redirecting_to_private_destination_is_refused_without_connection() {
        let (secret_addr, secret_connections) = origin(|_| ok(b"secret"));
        let secret_port = secret_addr.port();
        let (public_addr, public_connections) = origin(move |path| match path {
            "/to-literal" => redirect(&format!("http://{secret_addr}/secret")),
            "/to-named" => redirect(&format!("http://internal.example:{secret_port}/secret")),
            "/to-mixed" => redirect(&format!("http://mixed.example:{secret_port}/secret")),
            _ => ok(b"public"),
        });

        let client = Client::with_dns(TestDns {
            lookup: Arc::new(|host| match host {
                "public.example" => vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))],
                "internal.example" => vec![IpAddr::V4(Ipv4Addr::LOCALHOST)],
                "mixed.example" => vec![
                    IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)),
                    IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1)),
                ],
                _ => Vec::new(),
            }),
            route_public: IpAddr::V4(Ipv4Addr::LOCALHOST),
        });

        let to_literal = client
            .fetch(
                &fetch_of(
                    &format!("http://public.example:{}/to-literal", public_addr.port()),
                    false,
                ),
                None,
            )
            .await;
        assert_eq!(
            to_literal.unwrap_err(),
            "the URL redirects to an address that is not public"
        );

        for path in ["/to-named", "/to-mixed"] {
            let refused = client
                .fetch(
                    &fetch_of(
                        &format!("http://public.example:{}{path}", public_addr.port()),
                        false,
                    ),
                    None,
                )
                .await;
            assert_eq!(
                refused.unwrap_err(),
                "the URL redirects to a host that resolves to an address that is not public",
                "{path}"
            );
        }

        assert_eq!(public_connections.load(Ordering::SeqCst), 3);
        assert_eq!(secret_connections.load(Ordering::SeqCst), 0);
    }

    /// Redirects from `https` to `http` are refused even when `allow_private` is enabled, while
    /// `https -> https` and `http -> https` remain permitted.
    #[test]
    fn https_to_http_redirect_downgrade_is_refused() {
        let https = Url::parse("https://public.example/start").unwrap();
        let http = Url::parse("http://public.example/start").unwrap();

        for downgraded in ["http://public.example/next", "HTTP://public.example/next"] {
            let header = reqwest::header::HeaderValue::from_str(downgraded).unwrap();
            let err = redirect_target(&https, Some(&header), true).unwrap_err();
            assert_eq!(err, "the URL redirects from https to http");
        }

        let same = reqwest::header::HeaderValue::from_static("https://public.example/next");
        assert_eq!(
            redirect_target(&https, Some(&same), false)
                .unwrap()
                .as_str(),
            "https://public.example/next"
        );
        assert_eq!(
            redirect_target(&http, Some(&same), false).unwrap().as_str(),
            "https://public.example/next"
        );
    }

    /// A fetch follows at most `max_redirects` redirects: a chain of three passes under a limit of
    /// three and fails under a limit of two, naming the limit.
    #[tokio::test]
    async fn redirects_are_followed_up_to_the_limit() {
        let client = Client::new();
        let (address, _) = origin(|path| match path {
            "/0" => redirect("/1"),
            "/1" => redirect("/2"),
            "/2" => redirect("/medium"),
            _ => ok(b"the medium"),
        });
        let url = format!("http://{address}/0");

        let followed = client.fetch(&fetch_of(&url, true), None).await.unwrap();
        assert_eq!(read(followed), b"the medium");

        let limited = client
            .fetch(
                &MediaFetch {
                    max_redirects: 2,
                    ..fetch_of(&url, true)
                },
                None,
            )
            .await;
        assert_eq!(limited.unwrap_err(), "the URL redirects more than 2 times");
    }

    /// A medium longer than `max_bytes` is refused, whether its length is declared or not, and
    /// so is a status other than success.
    #[tokio::test]
    async fn an_oversized_medium_and_a_failed_status_are_refused() {
        let client = Client::new();
        let (address, _) = origin(|path| match path {
            "/declared" => ok(&[7; 64]),
            // One chunk of 64 bytes (`40` in hexadecimal), then the last chunk.
            "/chunked" => {
                let mut response = b"HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\
                                     connection: close\r\n\r\n40\r\n"
                    .to_vec();
                response.extend_from_slice(&[7; 64]);
                response.extend_from_slice(b"\r\n0\r\n\r\n");
                response
            }
            _ => {
                b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_vec()
            }
        });
        for path in ["/declared", "/chunked"] {
            let refused = client
                .fetch(
                    &MediaFetch {
                        max_bytes: 63,
                        ..fetch_of(&format!("http://{address}{path}"), true)
                    },
                    None,
                )
                .await;
            assert_eq!(
                refused.unwrap_err(),
                "the medium exceeds 63 bytes",
                "{path}"
            );
        }
        let missing = client
            .fetch(&fetch_of(&format!("http://{address}/missing"), true), None)
            .await;
        assert_eq!(missing.unwrap_err(), "the URL returned HTTP status 404");
    }

    /// An origin that never answers is given up once the fetch's time limit passed.
    #[tokio::test]
    async fn a_fetch_ends_at_its_time_limit() {
        let client = Client::new();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        // The origin accepts and holds the connection open without answering.
        let held = std::thread::spawn(move || listener.accept().map(|(stream, _)| stream));

        let refused = client
            .fetch(
                &MediaFetch {
                    timeout: Duration::from_millis(300),
                    ..fetch_of(&format!("http://{address}/slow"), true)
                },
                None,
            )
            .await;
        assert_eq!(
            refused.unwrap_err(),
            "the URL's fetch did not complete within 300 ms"
        );
        drop(held.join());
    }

    /// An origin that sends headers and a partial body, then stalls, fails at the per-chunk idle
    /// read timeout rather than waiting for a longer overall `fetch.timeout`.
    #[tokio::test]
    async fn a_stalled_body_fails_at_the_idle_read_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let server = std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            let _ = reader.read_line(&mut line);
            loop {
                let mut header = String::new();
                if reader.read_line(&mut header).unwrap_or(0) == 0 || header == "\r\n" {
                    break;
                }
            }
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\ncontent-length: 1024\r\nconnection: close\r\n\r\nhead",
            );
            let _ = stream.flush();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let client = Client::with_idle_timeout(Duration::from_millis(200));
        let started = std::time::Instant::now();
        let refused = client
            .fetch(
                &MediaFetch {
                    timeout: Duration::from_secs(10),
                    ..fetch_of(&format!("http://{address}/stall-body"), true)
                },
                None,
            )
            .await;
        let elapsed = started.elapsed();
        let _ = done_tx.send(());
        let _ = server.join();

        assert_eq!(
            refused.unwrap_err(),
            "the URL stopped sending data for 200 ms"
        );
        assert!(elapsed < Duration::from_secs(2), "elapsed={elapsed:?}");
    }

    /// Only `http` and `https` are fetched.
    #[tokio::test]
    async fn other_schemes_are_refused() {
        let client = Client::new();
        let refused = client
            .fetch(&fetch_of("ftp://example.com/a.png", true), None)
            .await;
        assert_eq!(
            refused.unwrap_err(),
            "the URL's scheme is neither http nor https"
        );
    }
}
