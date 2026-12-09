//! What the TLS codec asks its caller for: random bytes, the CPU's
//! instructions, the time and the trusted roots.

use std::fs::File;
use std::io::Read;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use torajs_tls::torajs_crypto::cpu::{CpuFeatures, Feature};
use torajs_tls::torajs_crypto::rand::{EntropyError, EntropySource};
use torajs_tls::torajs_x509::{TrustAnchor, UnixTime};
use torajs_trust_roots::DerSet;

/// Random bytes from the kernel.
pub(super) struct OsEntropy;

impl EntropySource for OsEntropy {
    fn fill(&mut self, buf: &mut [u8]) -> Result<(), EntropyError> {
        static URANDOM: OnceLock<Option<File>> = OnceLock::new();
        let file = URANDOM.get_or_init(|| File::open("/dev/urandom").ok());
        let Some(mut file) = file.as_ref() else {
            return Err(EntropyError);
        };
        file.read_exact(buf).map_err(|_| EntropyError)
    }
}

/// The hardware instructions this CPU has.
pub(super) fn cpu() -> CpuFeatures {
    static CPU: OnceLock<CpuFeatures> = OnceLock::new();
    *CPU.get_or_init(|| {
        #[cfg(target_arch = "aarch64")]
        let found = {
            use std::arch::is_aarch64_feature_detected as has;
            [
                (has!("aes"), Feature::Aarch64Aes),
                (has!("pmull"), Feature::Aarch64Pmull),
                (has!("sha2"), Feature::Aarch64Sha2),
                (has!("neon"), Feature::Aarch64Neon),
            ]
        };
        #[cfg(target_arch = "x86_64")]
        let found = {
            use std::arch::is_x86_feature_detected as has;
            [
                (has!("aes"), Feature::X86Aes),
                (has!("pclmulqdq"), Feature::X86Pclmulqdq),
                (has!("sha"), Feature::X86Sha),
                (has!("ssse3"), Feature::X86Ssse3),
            ]
        };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let found: [(bool, Feature); 0] = [];
        found
            .into_iter()
            .filter(|(on, _)| *on)
            .fold(CpuFeatures::portable(), |c, (_, f)| {
                // SAFETY: the feature was detected on this CPU just above
                unsafe { c.with(f) }
            })
    })
}

pub(super) fn now() -> UnixTime {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    UnixTime::from_secs(secs)
}

/// The platform's trusted roots, read once per process and kept for its
/// lifetime; roots that are expired or not CA certificates at that moment
/// are left out.
pub(super) fn anchors() -> Result<&'static [TrustAnchor<'static>], String> {
    static ANCHORS: OnceLock<Result<&'static [TrustAnchor<'static>], String>> = OnceLock::new();
    ANCHORS
        .get_or_init(|| {
            let ders: &'static [Box<[u8]>] = Box::leak(roots()?.into_vec().into_boxed_slice());
            let now = now();
            let anchors: Vec<TrustAnchor<'static>> = ders
                .iter()
                .filter_map(|der| TrustAnchor::from_root_cert_der(der, now).ok())
                .collect();
            if anchors.is_empty() {
                return Err("no trusted root certificates found".to_owned());
            }
            Ok(&*Box::leak(anchors.into_boxed_slice()))
        })
        .clone()
}

#[cfg(target_os = "macos")]
fn roots() -> Result<DerSet, String> {
    torajs_trust_roots::darwin::load().map_err(|e| format!("reading the system roots: {e:?}"))
}

#[cfg(not(target_os = "macos"))]
fn roots() -> Result<DerSet, String> {
    use std::ffi::OsStr;
    use std::os::unix::ffi::{OsStrExt, OsStringExt};
    use torajs_trust_roots::{Fs, FsError};

    struct StdFs;

    fn error(e: &std::io::Error) -> FsError {
        if e.kind() == std::io::ErrorKind::NotFound {
            FsError::NotFound
        } else {
            FsError::Other
        }
    }

    impl Fs for StdFs {
        fn read_file(&mut self, path: &[u8], out: &mut Vec<u8>) -> Result<(), FsError> {
            let bytes = std::fs::read(OsStr::from_bytes(path)).map_err(|e| error(&e))?;
            out.extend_from_slice(&bytes);
            Ok(())
        }

        fn read_dir(&mut self, path: &[u8], entry: &mut dyn FnMut(&[u8])) -> Result<(), FsError> {
            for e in std::fs::read_dir(OsStr::from_bytes(path)).map_err(|e| error(&e))? {
                let name = e.map_err(|e| error(&e))?.file_name().into_vec();
                entry(&name);
            }
            Ok(())
        }
    }

    let file = std::env::var_os("SSL_CERT_FILE").map(OsStringExt::into_vec);
    let dir = std::env::var_os("SSL_CERT_DIR").map(OsStringExt::into_vec);
    let mut set = DerSet::new();
    torajs_trust_roots::linux::load(&mut StdFs, file.as_deref(), dir.as_deref(), &mut set);
    Ok(set)
}
