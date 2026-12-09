//! A TLS connection over a tokio TCP stream.

use std::collections::HashSet;
use std::io;
use std::mem::ManuallyDrop;
use std::net::IpAddr;
use std::sync::Mutex;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use torajs_tls::client::{
    ClientConfig, ClientHello, Connection, DnsName, RECOMMENDED_BUFFER_LEN, ServerCheck,
};
use torajs_tls::torajs_x509::{ServerName, Verifier};
use torajs_tls::{CipherSuite, MIN_BUFFER_LEN, ProtocolVersion};

use super::os;

static ALPN: [&[u8]; 1] = [b"http/1.1"];

/// A host name kept for the life of the process: the codec borrows the name
/// for as long as a connection lives. One copy per distinct host.
fn interned(host: &str) -> &'static str {
    static HOSTS: Mutex<Option<HashSet<&'static str>>> = Mutex::new(None);
    let mut hosts = HOSTS.lock().unwrap_or_else(|e| e.into_inner());
    let hosts = hosts.get_or_insert_with(HashSet::new);
    match hosts.get(host) {
        Some(h) => h,
        None => {
            let h: &'static str = Box::leak(host.to_owned().into_boxed_str());
            hosts.insert(h);
            h
        }
    }
}

pub(super) fn tls_error(e: torajs_tls::Error) -> io::Error {
    io::Error::other(format!("tls: {e}"))
}

pub(super) struct Tls {
    // borrows the two buffers below; dropped before they are freed
    conn: ManuallyDrop<Connection<'static, 'static, Verifier<'static>>>,
    recv: *mut [u8],
    send: *mut [u8],
    tcp: TcpStream,
}

// SAFETY: the pointers are to buffers this value alone owns
unsafe impl Send for Tls {}

impl Drop for Tls {
    fn drop(&mut self) {
        // SAFETY: the connection is dropped once, here, and nothing uses the
        // buffers after it; they came from `Box::into_raw` in `connect`
        unsafe {
            ManuallyDrop::drop(&mut self.conn);
            drop(Box::from_raw(self.recv));
            drop(Box::from_raw(self.send));
        }
    }
}

impl Tls {
    /// Handshake with `host` (a DNS name, or an IP address without
    /// brackets) over `tcp`.
    pub(super) async fn connect(tcp: TcpStream, host: &str) -> io::Result<Self> {
        let anchors = os::anchors().map_err(io::Error::other)?;
        let now = os::now();
        let host = interned(host);
        let mut config = ClientConfig::new()
            .with_alpn(&ALPN)
            .and_then(|c| {
                c.with_min_version(ProtocolVersion::Tls12)
                    .with_tls12_cipher_suites(CipherSuite::DEFAULT_TLS12)
            })
            .map_err(tls_error)?;
        let mut check = ServerCheck::new(Verifier::new(anchors), now);
        if host.parse::<IpAddr>().is_ok() {
            let name =
                ServerName::try_from(host).map_err(|e| io::Error::other(format!("tls: {e:?}")))?;
            check = check.with_server_name(name);
        } else {
            config = config.with_server_name(DnsName::new(host).map_err(tls_error)?);
        }
        let hello = ClientHello::new(config, &mut os::OsEntropy).map_err(tls_error)?;
        let recv = Box::into_raw(vec![0u8; RECOMMENDED_BUFFER_LEN].into_boxed_slice());
        let send = Box::into_raw(vec![0u8; MIN_BUFFER_LEN].into_boxed_slice());
        // SAFETY: both buffers are live until `Drop`, which drops the
        // connection first, and nothing else refers to them
        let conn = unsafe { Connection::new(hello, check, os::cpu(), &mut *recv, &mut *send) };
        let conn = match conn {
            Ok(c) => c,
            Err(e) => {
                // SAFETY: no connection holds the buffers
                unsafe {
                    drop(Box::from_raw(recv));
                    drop(Box::from_raw(send));
                }
                return Err(tls_error(e));
            }
        };
        let mut tls = Self {
            conn: ManuallyDrop::new(conn),
            recv,
            send,
            tcp,
        };
        tls.handshake().await?;
        Ok(tls)
    }

    async fn flush(&mut self) -> io::Result<()> {
        while !self.conn.send_buf().is_empty() {
            let n = self.tcp.write(self.conn.send_buf()).await?;
            if n == 0 {
                return Err(io::ErrorKind::WriteZero.into());
            }
            self.conn.send_ack(n).map_err(tls_error)?;
        }
        Ok(())
    }

    /// Read from the socket into the codec once; false at the end of the
    /// stream.
    async fn fill(&mut self) -> io::Result<bool> {
        let room = self.conn.recv_buf();
        if room.is_empty() {
            return Err(io::Error::other("tls: receive buffer full"));
        }
        let n = self.tcp.read(room).await?;
        if n == 0 {
            return Ok(false);
        }
        if let Err(e) = self.conn.recv_ack(n) {
            // the alert for the failure, best effort
            let _ = self.flush().await;
            return Err(tls_error(e));
        }
        Ok(true)
    }

    async fn handshake(&mut self) -> io::Result<()> {
        loop {
            self.flush().await?;
            if !self.conn.is_handshaking() {
                return Ok(());
            }
            if !self.fill().await? {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "tls: connection closed during the handshake",
                ));
            }
        }
    }

    /// Append the plaintext that is ready to `out`, waiting for some;
    /// 0 when the peer closed the TLS stream. A TCP close without that is
    /// an error, so a cut-off body is never taken for a whole one.
    pub(super) async fn read(&mut self, out: &mut Vec<u8>) -> io::Result<usize> {
        loop {
            let plain = self.conn.read_plain();
            if !plain.is_empty() {
                let n = plain.len();
                out.extend_from_slice(plain);
                self.conn.read_ack(n).map_err(tls_error)?;
                return Ok(n);
            }
            if self.conn.peer_closed() {
                return Ok(0);
            }
            if let Some(e) = self.conn.error() {
                return Err(tls_error(e));
            }
            // answers the codec owes the peer go out before waiting
            self.flush().await?;
            if !self.fill().await? {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "tls: connection closed without close_notify",
                ));
            }
        }
    }

    pub(super) async fn write_all(&mut self, mut data: &[u8]) -> io::Result<()> {
        while !data.is_empty() {
            let room = self.conn.write_plain().map_err(tls_error)?;
            if room.is_empty() {
                if self.conn.send_buf().is_empty() {
                    return Err(io::Error::other("tls: send buffer has no room"));
                }
                self.flush().await?;
                continue;
            }
            let n = room.len().min(data.len());
            room[..n].copy_from_slice(&data[..n]);
            self.conn.encrypt_in_place(n).map_err(tls_error)?;
            data = &data[n..];
        }
        self.flush().await
    }

    pub(super) fn tcp(&self) -> &TcpStream {
        &self.tcp
    }
}
