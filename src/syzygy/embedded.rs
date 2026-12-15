//! Write the built-in WDL tables to a temporary directory once, for Fathom's file API.
use std::ffi::CString;
use std::fs;
use std::io;
use std::os::unix::fs::DirBuilderExt;
use std::path::PathBuf;
use std::sync::OnceLock;

static DIRECTORY: OnceLock<Option<PathBuf>> = OnceLock::new();

extern "C" fn cleanup() {
    if let Some(Some(path)) = DIRECTORY.get() {
        let _ = fs::remove_dir_all(path);
    }
}

fn unpack() -> io::Result<PathBuf> {
    let parent = std::env::temp_dir();
    let pid = std::process::id();
    let mut suffix = 0;
    let directory = loop {
        let directory = parent.join(format!("logistician-wdl-{pid}-{suffix}"));
        match fs::DirBuilder::new().mode(0o700).create(&directory) {
            Ok(()) => break directory,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => suffix += 1,
            Err(e) => return Err(e),
        }
    };
    macro_rules! tables {
        ($($name:literal),+) => {
            [$(($name, include_bytes!(concat!("wdl/", $name, ".rtbw")).as_slice())),+]
        };
    }
    for (name, data) in tables!(
        "KRBvKR", "KRNvKR", "KNNvK", "KRBvK", "KRNvK", "KRvKR", "KRvKN", "KRvKB", "KRvK", "KBvK", "KNvK"
    ) {
        if let Err(e) = fs::write(directory.join(format!("{name}.rtbw")), data) {
            let _ = fs::remove_dir_all(&directory);
            return Err(e);
        }
    }
    unsafe extern "C" {
        fn atexit(callback: extern "C" fn()) -> std::ffi::c_int;
    }
    // SAFETY: cleanup has static lifetime and the C callback ABI.
    unsafe { atexit(cleanup) };
    Ok(directory)
}

pub(super) fn path() -> Option<CString> {
    let directory = DIRECTORY.get_or_init(|| unpack().ok()).as_ref()?;
    CString::new(directory.as_os_str().as_encoded_bytes()).ok()
}
