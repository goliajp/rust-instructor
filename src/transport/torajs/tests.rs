use std::future::poll_fn;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use super::TorajsTransport;
use crate::transport::{Body, Transport};
use crate::wire::{Headers, HttpRequest};

fn post(url: String, body: &[u8], stream: bool) -> HttpRequest {
    let mut headers = Headers::new();
    headers.push("content-type", "application/json");
    HttpRequest {
        method: "POST",
        url,
        headers,
        body: body.to_vec(),
        stream,
    }
}

fn full(body: Body) -> Vec<u8> {
    match body {
        Body::Full(b) => b,
        Body::Stream(_) => panic!("a streamed body"),
    }
}

/// Read one request; its head and body, or `None` when the client closed.
async fn request(sock: &mut TcpStream) -> Option<(String, Vec<u8>)> {
    let mut buf = Vec::new();
    let end = loop {
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
        if sock.read_buf(&mut buf).await.ok()? == 0 {
            return None;
        }
    };
    let head = String::from_utf8(buf[..end].to_vec()).unwrap();
    let len = head
        .lines()
        .find_map(|l| {
            l.to_ascii_lowercase()
                .strip_prefix("content-length: ")?
                .parse()
                .ok()
        })
        .unwrap_or(0usize);
    while buf.len() < end + len {
        sock.read_buf(&mut buf).await.ok()?;
    }
    Some((head, buf[end..end + len].to_vec()))
}

/// A server that answers by request path; returns its address and the
/// count of connections it accepted.
async fn serve() -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = format!("http://{}", listener.local_addr().unwrap());
    let accepted = Arc::new(AtomicUsize::new(0));
    let count = accepted.clone();
    tokio::spawn(async move {
        loop {
            let (mut sock, _) = listener.accept().await.unwrap();
            count.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                while let Some((head, body)) = request(&mut sock).await {
                    let path = head.split(' ').nth(1).unwrap().to_owned();
                    let answer: Vec<u8> = match path.as_str() {
                        "/echo" => {
                            let mut a = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
                                body.len()
                            )
                            .into_bytes();
                            a.extend_from_slice(&body);
                            a
                        }
                        "/events" => {
                            let head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                                Transfer-Encoding: chunked\r\n\r\n";
                            sock.write_all(head).await.unwrap();
                            for i in 0..3 {
                                let event = format!("data: {i}\n\n");
                                let chunk = format!("{:x}\r\n{event}\r\n", event.len());
                                sock.write_all(chunk.as_bytes()).await.unwrap();
                                tokio::time::sleep(Duration::from_millis(60)).await;
                            }
                            b"0\r\n\r\n".to_vec()
                        }
                        "/short" => {
                            let a = b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nabc";
                            sock.write_all(a).await.unwrap();
                            return;
                        }
                        "/once" => {
                            let a = b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\n1";
                            sock.write_all(a).await.unwrap();
                            return;
                        }
                        "/hang" => std::future::pending().await,
                        "/limited" => b"HTTP/1.1 429 Too Many\r\nRetry-After: 2\r\n\
                            Content-Length: 4\r\n\r\nslow"
                            .to_vec(),
                        _ => b"HTTP/1.1 500 Oops\r\nContent-Length: 0\r\n\r\n".to_vec(),
                    };
                    if sock.write_all(&answer).await.is_err() {
                        return;
                    }
                }
            });
        }
    });
    (addr, accepted)
}

#[tokio::test]
async fn reuses_the_connection_and_frames_bodies() {
    let (addr, accepted) = serve().await;
    let t = TorajsTransport::new();
    for n in [0usize, 3, 40_000] {
        let body: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
        let r = t
            .send(post(format!("{addr}/echo"), &body, false))
            .await
            .unwrap();
        assert_eq!(r.status, 200);
        assert_eq!(full(r.body), body);
    }
    // an error status is a whole body even when a stream was asked for
    let r = t
        .send(post(format!("{addr}/limited"), b"{}", true))
        .await
        .unwrap();
    assert_eq!((r.status, r.headers.get("retry-after")), (429, Some("2")));
    assert_eq!(full(r.body), b"slow");
    assert_eq!(accepted.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_streamed_body_arrives_event_by_event_and_frees_the_connection() {
    let (addr, accepted) = serve().await;
    let t = TorajsTransport::new();
    let start = Instant::now();
    let r = t
        .send(post(format!("{addr}/events"), b"{}", true))
        .await
        .unwrap();
    let Body::Stream(mut body) = r.body else {
        panic!("a whole body");
    };
    let mut parts = Vec::new();
    let mut first_at = None;
    loop {
        let mut buf = Vec::new();
        let n = poll_fn(|cx| body.as_mut().poll_read(cx, &mut buf))
            .await
            .unwrap();
        if n == 0 {
            break;
        }
        first_at.get_or_insert_with(|| start.elapsed());
        parts.push(String::from_utf8(buf).unwrap());
    }
    assert_eq!(parts.concat(), "data: 0\n\ndata: 1\n\ndata: 2\n\n");
    assert!(parts.len() >= 3, "{parts:?}");
    // the first event is handed over before the server has sent the last
    assert!(
        first_at.unwrap() < Duration::from_millis(100),
        "{first_at:?}"
    );
    assert!(start.elapsed() >= Duration::from_millis(150));
    // read again after the end
    let n = poll_fn(|cx| body.as_mut().poll_read(cx, &mut Vec::new()))
        .await
        .unwrap();
    assert_eq!(n, 0);
    let r = t
        .send(post(format!("{addr}/echo"), b"x", false))
        .await
        .unwrap();
    assert_eq!(full(r.body), b"x");
    assert_eq!(accepted.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_stream_dropped_early_does_not_return_its_connection() {
    let (addr, accepted) = serve().await;
    let t = TorajsTransport::new();
    let r = t
        .send(post(format!("{addr}/events"), b"{}", true))
        .await
        .unwrap();
    let Body::Stream(mut body) = r.body else {
        panic!("a whole body");
    };
    let mut buf = Vec::new();
    poll_fn(|cx| body.as_mut().poll_read(cx, &mut buf))
        .await
        .unwrap();
    drop(body);
    let r = t
        .send(post(format!("{addr}/echo"), b"y", false))
        .await
        .unwrap();
    assert_eq!(full(r.body), b"y");
    assert_eq!(accepted.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn closed_idle_connections_cut_off_bodies_and_dropped_calls() {
    let (addr, accepted) = serve().await;
    let t = TorajsTransport::new();
    for _ in 0..3 {
        let r = t
            .send(post(format!("{addr}/once"), b"", false))
            .await
            .unwrap();
        assert_eq!(full(r.body), b"1");
        // let the server's close arrive
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(accepted.load(Ordering::SeqCst), 3);
    assert!(
        t.send(post(format!("{addr}/short"), b"", false))
            .await
            .is_err()
    );
    let call = t.send(post(format!("{addr}/hang"), b"", false));
    assert!(
        tokio::time::timeout(Duration::from_millis(50), call)
            .await
            .is_err()
    );
    let r = t
        .send(post(format!("{addr}/echo"), b"z", false))
        .await
        .unwrap();
    assert_eq!(full(r.body), b"z");
}

#[tokio::test]
async fn a_refused_connection_can_be_tried_again() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let t = TorajsTransport::new();
    let e = t
        .send(post(format!("http://127.0.0.1:{port}/"), b"", false))
        .await;
    assert!(e.err().unwrap().is_retryable());
    let e = t.send(post("ftp://x/".into(), b"", false)).await;
    assert!(!e.err().unwrap().is_retryable());
}

/// Needs the network: real servers, their certificates checked against
/// the system roots. Run with `--ignored`.
#[tokio::test]
#[ignore]
async fn live_tls() {
    let t = TorajsTransport::new();
    for url in [
        "https://api.openai.com/v1/chat/completions",
        "https://api.anthropic.com/v1/messages",
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent",
    ] {
        for _ in 0..2 {
            let r = t
                .send(post(url.into(), b"{}", false))
                .await
                .unwrap_or_else(|e| panic!("{url}: {e}"));
            assert!((400..500).contains(&r.status), "{url}: {}", r.status);
            assert!(!full(r.body).is_empty(), "{url}");
        }
    }
    for url in [
        "https://expired.badssl.com/",
        "https://wrong.host.badssl.com/",
        "https://self-signed.badssl.com/",
        "https://untrusted-root.badssl.com/",
    ] {
        let e = t.send(post(url.into(), b"", false)).await;
        assert!(e.is_err(), "{url}");
    }
}
