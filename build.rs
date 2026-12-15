use std::{env, fs, path::PathBuf, process::Command};

/// The net's size and the start of its 64-byte header (the rest is zeros).
const NET_BYTES: usize = 66_560_832;
const NET_HEADER: &[u8] = b"logistician k32thrbp-s192-sf v1\n";

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    net();
    syzygy();
}

/// Pass the path of the net to embed as NET_FILE: $EVALFILE, else nets/default.nnue. The
/// browser build embeds none: the page loads the net at run time.
fn net() {
    println!("cargo::rerun-if-env-changed=EVALFILE");
    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32") {
        return;
    }
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let path = match env::var("EVALFILE") {
        Ok(p) if !p.is_empty() => root.join(p),
        _ => root.join("nets/default.nnue"),
    };
    println!("cargo::rerun-if-changed={}", path.display());
    let bytes = fs::read(&path)
        .unwrap_or_else(|e| panic!("{}: {e} (run tools/fetch_net.sh, or set EVALFILE)", path.display()));
    let mut header = [0u8; 64];
    header[..NET_HEADER.len()].copy_from_slice(NET_HEADER);
    if bytes.len() != NET_BYTES || bytes[..64] != header {
        panic!("{} is not a Logistician net", path.display());
    }
    println!("cargo::rustc-env=NET_FILE={}", path.canonicalize().unwrap().display());
}

/// Compile the vendored Fathom prober.
fn syzygy() {
    if env::var_os("CARGO_FEATURE_SYZYGY").is_none() {
        return;
    }
    println!("cargo::rerun-if-changed=vendor/fathom/src");
    println!("cargo::rerun-if-changed=src/syzygy/fathom.c");
    println!("cargo::rerun-if-env-changed=CC");
    println!("cargo::rerun-if-env-changed=AR");
    let cc = env::var_os("CC").unwrap_or_else(|| "cc".into());
    let ar = env::var_os("AR").unwrap_or_else(|| "ar".into());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut archive = Command::new(ar);
    archive.arg("crs").arg(out.join("libfathom.a"));
    for (source, object) in
        [("vendor/fathom/src/tbprobe.c", "tbprobe.o"), ("src/syzygy/fathom.c", "fathom.o")]
    {
        let object = out.join(object);
        run(Command::new(&cc)
            .args([
                "-std=c99",
                "-D_POSIX_C_SOURCE=200809L",
                "-O2",
                "-fPIE",
                "-pthread",
                "-DTB_NO_HELPER_API",
                "-Ivendor/fathom/src",
                "-c",
                source,
                "-o",
            ])
            .arg(&object));
        archive.arg(object);
    }
    run(&mut archive);
    println!("cargo::rustc-link-search=native={}", out.display());
    println!("cargo::rustc-link-lib=static=fathom");
}

fn run(command: &mut Command) {
    let status = command.status().unwrap_or_else(|error| panic!("{command:?}: {error}"));
    assert!(status.success(), "{command:?} failed with {status}");
}
