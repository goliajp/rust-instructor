//! The parts of an `http://` or `https://` URL a request needs.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Url<'u> {
    pub(super) tls: bool,
    /// The host as written, an IPv6 address without its brackets.
    pub(super) host: &'u str,
    pub(super) port: u16,
    authority: &'u str,
    target: &'u str,
}

impl<'u> Url<'u> {
    pub(super) fn parse(url: &'u str) -> Result<Self, String> {
        let (tls, rest) = if let Some(r) = url.strip_prefix("https://") {
            (true, r)
        } else if let Some(r) = url.strip_prefix("http://") {
            (false, r)
        } else {
            return Err(format!("unsupported url scheme: {url}"));
        };
        let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        let (authority, tail) = rest.split_at(end);
        if authority.is_empty() || authority.contains('@') {
            return Err(format!("unsupported url authority: {url}"));
        }
        let (host, port) = match authority.strip_prefix('[') {
            Some(v6) => {
                let (host, after) = v6.split_once(']').ok_or("unclosed `[` in url")?;
                (host, after.strip_prefix(':'))
            }
            None => match authority.rsplit_once(':') {
                Some((h, p)) => (h, Some(p)),
                None => (authority, None),
            },
        };
        let port = match port {
            Some(p) => p.parse().map_err(|_| format!("bad port in url: {url}"))?,
            None if tls => 443,
            None => 80,
        };
        if host.is_empty() {
            return Err(format!("no host in url: {url}"));
        }
        let target = tail.split('#').next().unwrap_or("");
        if target.starts_with('?') {
            return Err(format!("a query without a path in url: {url}"));
        }
        Ok(Self {
            tls,
            host,
            port,
            authority,
            target,
        })
    }

    /// The `Host` field: the authority as written.
    pub(super) fn authority(&self) -> &'u str {
        self.authority
    }

    /// The request target: path and query, `/` when the URL has none.
    pub(super) fn target(&self) -> &'u str {
        if self.target.is_empty() {
            "/"
        } else {
            self.target
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Url;

    #[test]
    fn parts() {
        let u = Url::parse("https://api.openai.com/v1/embeddings?x=1#f").unwrap();
        assert!(u.tls);
        assert_eq!((u.host, u.port), ("api.openai.com", 443));
        assert_eq!(u.authority(), "api.openai.com");
        assert_eq!(u.target(), "/v1/embeddings?x=1");

        let u = Url::parse("http://127.0.0.1:8080").unwrap();
        assert!(!u.tls);
        assert_eq!((u.host, u.port), ("127.0.0.1", 8080));
        assert_eq!(u.authority(), "127.0.0.1:8080");
        assert_eq!(u.target(), "/");

        let u = Url::parse("http://[::1]:9/a").unwrap();
        assert_eq!((u.host, u.port), ("::1", 9));
        assert_eq!(u.authority(), "[::1]:9");

        let u = Url::parse("http://[::1]/a").unwrap();
        assert_eq!((u.host, u.port), ("::1", 80));
    }

    #[test]
    fn refused() {
        for bad in [
            "ftp://x/",
            "https://",
            "https://user:pw@host/",
            "http://host:99999/",
            "http://[::1/",
            "http://:80/",
            "http://host?x=1",
        ] {
            assert!(Url::parse(bad).is_err(), "{bad}");
        }
    }
}
