//! One HTTP/1.1 exchange over an open connection, its body read in steps.

use std::io;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use torajs_http1::{
    BodyDecoder, BodyKind, Framing, Limits, Progress, ResponseHead, Version, encode_request_head,
};

use super::tls::Tls;
use super::url::Url;
use crate::wire::HttpRequest;

/// Most interim (1xx) responses read before the final one.
const MAX_INTERIM: usize = 16;
const MAX_HEAD: usize = 64 * 1024;
/// A request body up to this size goes out in one write with its head.
const JOIN_BODY: usize = 16 * 1024;

pub(super) enum Stream {
    Plain(TcpStream),
    Tls(Box<Tls>),
}

impl Stream {
    /// Append what arrives to `out`; 0 at the end of the stream.
    async fn read(&mut self, out: &mut Vec<u8>) -> io::Result<usize> {
        match self {
            Stream::Plain(tcp) => {
                out.reserve(16 * 1024);
                tcp.read_buf(out).await
            }
            Stream::Tls(tls) => tls.read(out).await,
        }
    }

    async fn write_all(&mut self, data: &[u8]) -> io::Result<()> {
        match self {
            Stream::Plain(tcp) => tcp.write_all(data).await,
            Stream::Tls(tls) => tls.write_all(data).await,
        }
    }

    /// An idle connection that has bytes waiting or was closed cannot
    /// carry another request.
    pub(super) fn is_stale(&self) -> bool {
        let tcp = match self {
            Stream::Plain(tcp) => tcp,
            Stream::Tls(tls) => tls.tcp(),
        };
        !matches!(tcp.try_read(&mut [0u8; 1]), Err(e) if e.kind() == io::ErrorKind::WouldBlock)
    }
}

/// Why an exchange failed before its head was read, and whether any byte
/// of a response had arrived: a reused connection that the server closed
/// in the meantime fails with none, and the request can go out again on a
/// new one.
pub(super) struct Failed {
    pub(super) error: io::Error,
    pub(super) nothing_received: bool,
}

pub(super) struct Head {
    pub(super) status: u16,
    pub(super) headers: Vec<(String, String)>,
}

/// A response whose head has been read; the body comes from [`Live::next`].
pub(super) struct Live {
    stream: Stream,
    decoder: BodyDecoder,
    // received and not yet decoded
    buf: Vec<u8>,
    done: bool,
    reusable: bool,
}

fn invalid(what: impl std::fmt::Debug) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("http: {what:?}"))
}

fn request_head(req: &HttpRequest, url: &Url<'_>) -> io::Result<Vec<u8>> {
    let mut headers: Vec<(&str, &[u8])> = vec![("host", url.authority().as_bytes())];
    for (k, v) in req.headers.iter() {
        headers.push((k, v.as_bytes()));
    }
    let framing = if req.body.is_empty() && req.method == "GET" {
        Framing::Unframed
    } else {
        Framing::Length(req.body.len() as u64)
    };
    let mut out = Vec::with_capacity(512 + req.body.len().min(JOIN_BODY));
    encode_request_head(
        &mut out,
        req.method,
        url.target(),
        Version::Http11,
        &headers,
        framing,
    )
    .map_err(invalid)?;
    Ok(out)
}

/// Send `req` on `stream` and read the head of the answer.
pub(super) async fn start(
    mut stream: Stream,
    req: &HttpRequest,
    url: &Url<'_>,
) -> Result<(Head, Live), Failed> {
    let mut received = false;
    match head(&mut stream, req, url, &mut received).await {
        Ok((head, decoder, buf, reusable)) => Ok((
            head,
            Live {
                stream,
                decoder,
                buf,
                done: false,
                reusable,
            },
        )),
        Err(error) => Err(Failed {
            error,
            nothing_received: !received,
        }),
    }
}

async fn head(
    stream: &mut Stream,
    req: &HttpRequest,
    url: &Url<'_>,
    received: &mut bool,
) -> io::Result<(Head, BodyDecoder, Vec<u8>, bool)> {
    let mut out = request_head(req, url)?;
    if req.body.len() <= JOIN_BODY {
        out.extend_from_slice(&req.body);
        stream.write_all(&out).await?;
    } else {
        stream.write_all(&out).await?;
        stream.write_all(&req.body).await?;
    }

    let limits = Limits::new().max_head_len(MAX_HEAD);
    let mut buf: Vec<u8> = Vec::new();
    let mut interim = 0;
    let head = loop {
        match ResponseHead::parse(&buf, &limits).map_err(invalid)? {
            Progress::Complete { consumed, value } => {
                buf.drain(..consumed);
                let status = value.status();
                if !(100..200).contains(&status) {
                    break value;
                }
                interim += 1;
                if status == 101 || interim > MAX_INTERIM {
                    return Err(invalid("unexpected interim response"));
                }
            }
            Progress::Incomplete => {
                if stream.read(&mut buf).await? == 0 {
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
                *received = true;
            }
        }
    };
    let kind = head.body_kind(req.method);
    let headers = head
        .headers()
        .iter()
        .filter_map(|h| {
            let v = std::str::from_utf8(h.value()).ok()?;
            Some((h.name().to_owned(), v.to_owned()))
        })
        .collect();
    Ok((
        Head {
            status: head.status(),
            headers,
        },
        BodyDecoder::with_limits(kind, &limits),
        buf,
        head.keep_alive() && kind != BodyKind::UntilClose,
    ))
}

impl Live {
    /// Append the next part of the body to `out`, waiting for some;
    /// 0 when the body is complete.
    pub(super) async fn next(&mut self, out: &mut Vec<u8>) -> io::Result<usize> {
        let before = out.len();
        loop {
            if self.done {
                return Ok(0);
            }
            match self.decoder.decode(&self.buf, out).map_err(invalid)? {
                Progress::Complete { consumed, .. } => {
                    // bytes after the body: not a connection to use again
                    self.reusable &= consumed == self.buf.len();
                    self.done = true;
                }
                Progress::Incomplete => {}
            }
            self.buf.clear();
            if out.len() > before {
                return Ok(out.len() - before);
            }
            if !self.done && self.stream.read(&mut self.buf).await? == 0 {
                self.decoder.finish().map_err(invalid)?;
                self.done = true;
                self.reusable = false;
            }
        }
    }

    /// The whole of the remaining body.
    pub(super) async fn rest(&mut self) -> io::Result<Vec<u8>> {
        let mut out = Vec::new();
        while self.next(&mut out).await? != 0 {}
        Ok(out)
    }

    /// The connection, when the body was read to its end and the server
    /// keeps the connection open.
    pub(super) fn into_reusable(self) -> Option<Stream> {
        (self.done && self.reusable).then_some(self.stream)
    }
}
