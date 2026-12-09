//! [`Transport`] over tokio sockets with the Torajs HTTP/1.1 and TLS codecs.

mod http;
mod os;
mod tls;
mod url;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::io;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use tokio::net::TcpStream;

use self::http::{Head, Live, Stream, start};
use self::tls::Tls;
use self::url::Url;
use super::{Body, BodyStream, BoxFuture, HttpResponse, Transport};
use crate::error::TransportError;
use crate::wire::{Headers, HttpRequest};

/// How long an idle connection is kept for another request.
const IDLE: Duration = Duration::from_secs(60);
/// Most idle connections kept per host.
const MAX_IDLE: usize = 8;

type Key = (bool, String, u16);

/// [`Transport`] on tokio with HTTP/1.1 and TLS 1.3 / 1.2 from the Torajs
/// codecs and the platform's trusted roots (feature `torajs`, Unix only).
///
/// Connections are kept alive and reused per host; certificates are checked
/// against the system's trusted roots (`SSL_CERT_FILE` and `SSL_CERT_DIR`
/// are honoured on Linux). TLS 1.2 servers must support the extended
/// master secret. A streamed body arrives as the server sends it. There is
/// no proxy support, no HTTP/2, no redirect following and no response
/// decompression; use `ReqwestTransport` where those are needed.
///
/// ```rust,no_run
/// use instructors::Client;
/// use instructors::transport::TorajsTransport;
///
/// let client = Client::openai("sk-...").with_transport(TorajsTransport::new());
/// ```
#[derive(Debug, Clone, Default)]
pub struct TorajsTransport {
    pool: Arc<Pool>,
}

#[derive(Default)]
struct Pool {
    idle: Mutex<HashMap<Key, Vec<Idle>>>,
}

impl std::fmt::Debug for Pool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pool").finish_non_exhaustive()
    }
}

struct Idle {
    stream: Stream,
    since: Instant,
}

impl Pool {
    fn checkout(&self, key: &Key) -> Option<Stream> {
        let mut idle = self.idle.lock().unwrap_or_else(|e| e.into_inner());
        let list = idle.get_mut(key)?;
        while let Some(c) = list.pop() {
            if c.since.elapsed() < IDLE && !c.stream.is_stale() {
                return Some(c.stream);
            }
        }
        None
    }

    fn checkin(&self, key: Key, stream: Stream) {
        let mut idle = self.idle.lock().unwrap_or_else(|e| e.into_inner());
        let list = idle.entry(key).or_default();
        if list.len() < MAX_IDLE {
            list.push(Idle {
                stream,
                since: Instant::now(),
            });
        }
    }
}

fn connect_error(e: io::Error) -> TransportError {
    TransportError::from_source(e).retryable()
}

async fn open(url: &Url<'_>) -> Result<Stream, TransportError> {
    let mut last = None;
    let addrs = tokio::net::lookup_host((url.host, url.port))
        .await
        .map_err(connect_error)?;
    for addr in addrs {
        match TcpStream::connect(addr).await {
            Ok(tcp) => {
                tcp.set_nodelay(true).map_err(connect_error)?;
                if !url.tls {
                    return Ok(Stream::Plain(tcp));
                }
                let tls = Tls::connect(tcp, url.host).await.map_err(connect_error)?;
                return Ok(Stream::Tls(Box::new(tls)));
            }
            Err(e) => last = Some(e),
        }
    }
    Err(connect_error(last.unwrap_or_else(|| {
        io::Error::new(io::ErrorKind::NotFound, "the host has no address")
    })))
}

impl TorajsTransport {
    /// A transport with its own connection pool.
    pub fn new() -> Self {
        Self::default()
    }
}

async fn begin(
    pool: &Pool,
    req: &HttpRequest,
    url: &Url<'_>,
    key: &Key,
) -> Result<(Head, Live), TransportError> {
    if let Some(stream) = pool.checkout(key) {
        match start(stream, req, url).await {
            Ok(r) => return Ok(r),
            // the server closed the idle connection: once more on a new one
            Err(f) if f.nothing_received => {}
            Err(f) => return Err(TransportError::from_source(f.error)),
        }
    }
    let stream = open(url).await?;
    start(stream, req, url)
        .await
        .map_err(|f| TransportError::from_source(f.error))
}

type Step = (Live, io::Result<Vec<u8>>);

struct ChunkStream {
    // `None` while the response is inside the pending step, and after its end
    live: Option<Live>,
    pending: Option<BoxFuture<'static, Step>>,
    pool: Arc<Pool>,
    key: Option<Key>,
}

impl BodyStream for ChunkStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut Vec<u8>,
    ) -> Poll<Result<usize, TransportError>> {
        let this = &mut *self;
        if this.pending.is_none() {
            let Some(mut live) = this.live.take() else {
                return Poll::Ready(Ok(0));
            };
            this.pending = Some(Box::pin(async move {
                let mut out = Vec::new();
                let r = live.next(&mut out).await;
                (live, r.map(|_| out))
            }));
        }
        let fut = this.pending.as_mut().expect("set above");
        let (live, r) = std::task::ready!(fut.as_mut().poll(cx));
        this.pending = None;
        Poll::Ready(match r {
            Ok(part) if part.is_empty() => {
                if let (Some(stream), Some(key)) = (live.into_reusable(), this.key.take()) {
                    this.pool.checkin(key, stream);
                }
                Ok(0)
            }
            Ok(part) => {
                this.live = Some(live);
                buf.extend_from_slice(&part);
                Ok(part.len())
            }
            Err(e) => Err(TransportError::from_source(e)),
        })
    }
}

impl Transport for TorajsTransport {
    fn send(&self, req: HttpRequest) -> BoxFuture<'_, Result<HttpResponse, TransportError>> {
        let pool = self.pool.clone();
        Box::pin(async move {
            let url = Url::parse(&req.url).map_err(TransportError::new)?;
            let key: Key = (url.tls, url.host.to_owned(), url.port);
            let (head, mut live) = begin(&pool, &req, &url, &key).await?;
            let mut headers = Headers::new();
            for (k, v) in &head.headers {
                headers.push(k, v);
            }
            let body = if req.stream && (200..300).contains(&head.status) {
                Body::Stream(Box::pin(ChunkStream {
                    live: Some(live),
                    pending: None,
                    pool,
                    key: Some(key),
                }))
            } else {
                let body = live.rest().await.map_err(TransportError::from_source)?;
                if let Some(stream) = live.into_reusable() {
                    pool.checkin(key, stream);
                }
                Body::Full(body)
            };
            Ok(HttpResponse {
                status: head.status,
                headers,
                body,
            })
        })
    }

    fn sleep(&self, d: Duration) -> BoxFuture<'static, ()> {
        Box::pin(tokio::time::sleep(d))
    }
}
