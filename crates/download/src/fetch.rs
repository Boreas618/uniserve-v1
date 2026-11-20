//! SSRF-checked HTTP/HTTPS fetching for remote media and assets.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use reqwest::StatusCode;
use reqwest::header::{CONTENT_TYPE, LOCATION};
use thiserror::Error;
use url::Url;

use crate::error::{Error, Result};

/// Maximum redirect hops followed during a single fetch.
const MAX_REDIRECTS: usize = 5;

/// Default connect and total request timeout.
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

/// Policy controlling an HTTP fetch.
#[derive(Clone, Copy, Debug)]
pub struct FetchPolicy {
    /// Whether non-public (loopback, RFC1918, link-local, metadata) addresses are allowed.
    pub allow_private: bool,
    /// Maximum body bytes read before aborting.
    pub max_bytes: usize,
    /// Total request timeout.
    pub timeout: Duration,
}

impl Default for FetchPolicy {
    fn default() -> Self {
        Self {
            allow_private: false,
            max_bytes: 64 * 1024 * 1024,
            timeout: DEFAULT_TIMEOUT,
        }
    }
}

/// Fetched remote payload and optional media type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fetched {
    pub content_type: Option<String>,
    pub bytes: Vec<u8>,
}

/// Global unicast IPv6 allocation (`2000::/3`).
const GLOBAL_UNICAST: iprfc::Ipv6Net =
    iprfc::Ipv6Net::new_assert(Ipv6Addr::new(0x2000, 0, 0, 0, 0, 0, 0, 0), 3);

/// Returns whether `address` is a globally routable public unicast IP address (blocking RFC6890
/// special-purpose blocks, cloud metadata ranges, loopback, private networks, multicast, and
/// embedded IPv4 addresses inside IPv6).
pub fn is_public_address(address: IpAddr) -> bool {
    match address {
        IpAddr::V4(v4) => is_public_ipv4(v4),
        IpAddr::V6(v6) => match embedded_ipv4(v6) {
            Some(v4) => is_public_ipv4(v4),
            None => GLOBAL_UNICAST.contains(&v6) && !iprfc::RFC6890.contains(&v6),
        },
    }
}

fn is_public_ipv4(address: Ipv4Addr) -> bool {
    !address.is_multicast() && !iprfc::RFC6890.contains(&address)
}

fn embedded_ipv4(address: Ipv6Addr) -> Option<Ipv4Addr> {
    let bits = u128::from(address);
    const IPV4_MAPPED: u128 = 0xffff;
    const IPV4_TRANSLATED: u128 = 0xffff_0000;
    const NAT64: u128 = 0x0064_ff9b_0000_0000_0000_0000;
    if matches!(bits >> 32, IPV4_MAPPED | IPV4_TRANSLATED | NAT64) {
        return Some(Ipv4Addr::from(bits as u32));
    }
    if bits >> 112 == 0x2002 {
        return Some(Ipv4Addr::from((bits >> 80) as u32));
    }
    None
}

#[derive(Debug, Error)]
#[error("host resolves to a non-public address")]
struct NonPublicHost;

struct AddressResolver {
    allow_private: bool,
}

impl reqwest::dns::Resolve for AddressResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let allow_private = self.allow_private;
        Box::pin(async move {
            let addresses: Vec<SocketAddr> = tokio::net::lookup_host((name.as_str(), 0))
                .await?
                .collect();
            if !allow_private
                && addresses
                    .iter()
                    .any(|address| !is_public_address(address.ip()))
            {
                return Err(Box::new(NonPublicHost) as Box<dyn std::error::Error + Send + Sync>);
            }
            Ok(Box::new(addresses.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

fn validate_url(raw: &str, policy: FetchPolicy, redirected: bool) -> Result<Url> {
    let parsed = Url::parse(raw).map_err(|error| Error::invalid(format!("invalid URL: {error}")))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(Error::invalid(format!(
            "unsupported URL scheme {:?}",
            parsed.scheme()
        )));
    }
    if !policy.allow_private {
        match parsed.host() {
            Some(url::Host::Ipv4(v4)) if !is_public_address(IpAddr::V4(v4)) => {
                return Err(if redirected {
                    Error::NonPublicRedirect
                } else {
                    Error::NonPublicAddress
                });
            }
            Some(url::Host::Ipv6(v6)) if !is_public_address(IpAddr::V6(v6)) => {
                return Err(if redirected {
                    Error::NonPublicRedirect
                } else {
                    Error::NonPublicAddress
                });
            }
            None => return Err(Error::invalid("URL has no host")),
            _ => {}
        }
    }
    Ok(parsed)
}

fn map_transport_error(error: reqwest::Error, redirected: bool) -> Error {
    let error = error.without_url();
    let mut cause: &(dyn std::error::Error + 'static) = &error;
    loop {
        if cause.is::<NonPublicHost>() {
            return if redirected {
                Error::NonPublicRedirect
            } else {
                Error::NonPublicAddress
            };
        }
        match cause.source() {
            Some(next) => cause = next,
            None => break,
        }
    }
    Error::Transport(cause.to_string())
}

/// Fetches `url` over HTTP/HTTPS enforcing `policy` (SSRF check on every hop and size bound).
///
/// # Errors
///
/// Returns [`Error::NonPublicAddress`], [`Error::NonPublicRedirect`], [`Error::Status`],
/// [`Error::TooLarge`], [`Error::Transport`], or [`Error::Invalid`].
pub async fn fetch_url(url: &str, policy: FetchPolicy) -> Result<Fetched> {
    let client = reqwest::Client::builder()
        .timeout(policy.timeout)
        .redirect(reqwest::redirect::Policy::none())
        .dns_resolver(Arc::new(AddressResolver {
            allow_private: policy.allow_private,
        }))
        .build()
        .map_err(|error| Error::Transport(error.to_string()))?;

    let mut current = validate_url(url, policy, false)?;
    for hop in 0..=MAX_REDIRECTS {
        let redirected = hop > 0;
        let mut response = client
            .get(current.clone())
            .send()
            .await
            .map_err(|error| map_transport_error(error, redirected))?;
        let status = response.status();
        if matches!(
            status,
            StatusCode::MOVED_PERMANENTLY
                | StatusCode::FOUND
                | StatusCode::SEE_OTHER
                | StatusCode::TEMPORARY_REDIRECT
                | StatusCode::PERMANENT_REDIRECT
        ) {
            if hop == MAX_REDIRECTS {
                return Err(Error::Transport("too many redirects".to_owned()));
            }
            let location = response
                .headers()
                .get(LOCATION)
                .and_then(|value| value.to_str().ok())
                .ok_or_else(|| Error::Transport("redirect without Location header".to_owned()))?;
            let next = current
                .join(location)
                .map_err(|error| Error::invalid(format!("invalid redirect URL: {error}")))?;
            current = validate_url(next.as_str(), policy, true)?;
            continue;
        }
        if !status.is_success() {
            return Err(Error::Status(status.as_u16()));
        }
        let content_type = response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let mut bytes = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|error| map_transport_error(error, redirected))?
        {
            if bytes.len().saturating_add(chunk.len()) > policy.max_bytes {
                return Err(Error::TooLarge(policy.max_bytes));
            }
            bytes.extend_from_slice(&chunk);
        }
        return Ok(Fetched {
            content_type,
            bytes,
        });
    }
    Err(Error::Transport("too many redirects".to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssrf_policy_rejects_private_metadata_and_loopback_addresses() {
        for blocked in [
            "127.0.0.1",
            "10.0.0.1",
            "169.254.169.254",
            "100.100.100.200",
            "192.168.1.1",
            "::1",
            "fd00::1",
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
        ] {
            let addr: IpAddr = blocked.parse().unwrap();
            assert!(!is_public_address(addr), "{blocked} must be blocked");
        }
        for allowed in ["1.1.1.1", "8.8.8.8", "2606:4700:4700::1111"] {
            let addr: IpAddr = allowed.parse().unwrap();
            assert!(is_public_address(addr), "{allowed} must be allowed");
        }
    }

    #[tokio::test]
    async fn fetch_refuses_loopback_when_private_disallowed() {
        let err = fetch_url("http://127.0.0.1:9/secret", FetchPolicy::default())
            .await
            .unwrap_err();
        assert!(matches!(err, Error::NonPublicAddress));
    }
}
