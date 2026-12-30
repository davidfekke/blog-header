//! Fetch missing weights before inference. Existing local weights take precedence.
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::Path,
    process::{Command, Stdio},
};
use tempfile::NamedTempFile;

pub const QWEN: &str = "Qwen3-4B-Q4_K_M.gguf";
pub const KLEIN: &str = "flux-2-klein-4b-Q4_K_M.gguf";
pub const VAE: &str = "flux2_ae.safetensors";

struct Model {
    name: &'static str,
    source: &'static str,
    bytes: u64,
    sha256: &'static str,
}

const MODELS: [Model; 3] = [
    Model {
        name: QWEN,
        source: "unsloth/Qwen3-4B-GGUF/resolve/main",
        bytes: 2_497_281_312,
        sha256: "f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a",
    },
    Model {
        name: KLEIN,
        source: "unsloth/FLUX.2-klein-4B-GGUF/resolve/main",
        bytes: 2_604_311_104,
        sha256: "0b25d143c8469b342bc5af3bce92b783bf6b0636d285f7b2f75e38af63af9a15",
    },
    Model {
        name: VAE,
        source: "nvidia/PiD/resolve/main/checkpoints",
        bytes: 336_211_292,
        sha256: "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3",
    },
];

pub fn prepare(
    dir: &Path,
    prompt_only: bool,
    mut progress: impl FnMut(&'static str, u8),
) -> Result<()> {
    fs::create_dir_all(dir).with_context(|| format!("creating model folder {}", dir.display()))?;
    for model in &MODELS {
        if prompt_only && model.name != QWEN {
            continue;
        }
        model.ensure_local(dir, |file| {
            model.download(file, |p| progress(model.name, p))
        })?;
    }
    Ok(())
}

impl Model {
    fn download(&self, file: &mut File, mut progress: impl FnMut(u8)) -> Result<()> {
        let url = format!("https://huggingface.co/{}/{}", self.source, self.name);
        progress(0);
        let mut child = Command::new("/usr/bin/curl")
            .args([
                "-q",
                "-fsSL",
                "--proto",
                "=https",
                "--connect-timeout",
                "30",
                "--speed-limit",
                "1024",
                "--speed-time",
                "120",
                &url,
            ])
            .stdout(Stdio::piped())
            .spawn()
            .context("starting curl")?;
        let result = self.copy_verified(child.stdout.take().unwrap(), file, progress);
        if result.is_err() {
            let _ = child.kill();
        }
        let status = child.wait()?;
        if !status.success() && status.code().is_some() {
            anyhow::bail!("curl failed ({status}) fetching {url}");
        }
        result?;
        ensure!(status.success(), "curl interrupted fetching {url}");
        Ok(())
    }

    fn ensure_local(
        &self,
        dir: &Path,
        download: impl FnOnce(&mut File) -> Result<()>,
    ) -> Result<()> {
        let path = dir.join(self.name);
        if !path.try_exists()? {
            ensure!(!path.is_symlink(), "broken model link {}", path.display());
            let mut temp = NamedTempFile::new_in(dir)
                .with_context(|| format!("creating download in {}", dir.display()))?;
            download(temp.as_file_mut())
                .with_context(|| format!("downloading {}", path.display()))?;
            // A second generation may have completed the same download first.
            if let Err(e) = temp.persist_noclobber(&path)
                && e.error.kind() != std::io::ErrorKind::AlreadyExists
            {
                return Err(e.error).with_context(|| format!("saving {}", path.display()));
            }
        }
        ensure!(
            path.is_file(),
            "expected a model file at {}",
            path.display()
        );
        File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        Ok(())
    }

    fn copy_verified(
        &self,
        mut input: impl Read,
        file: &mut File,
        mut progress: impl FnMut(u8),
    ) -> Result<()> {
        let mut hash = Sha256::new();
        let mut buf = vec![0; 128 * 1024];
        let mut received = 0;
        let mut last = 0;
        loop {
            let n = input.read(&mut buf)?;
            if n == 0 {
                break;
            }
            received += n as u64;
            ensure!(received <= self.bytes, "download exceeds expected size");
            file.write_all(&buf[..n])?;
            hash.update(&buf[..n]);
            let percent = (received * 100 / self.bytes) as u8;
            if percent > last {
                progress(percent);
                last = percent;
            }
        }
        ensure!(
            received == self.bytes,
            "received {received} of {} bytes",
            self.bytes
        );
        ensure!(
            hex::encode(hash.finalize()) == self.sha256,
            "SHA-256 mismatch"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TINY: Model = Model {
        name: "tiny.gguf",
        source: "",
        bytes: 3,
        sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    };

    #[test]
    fn installs_verified_file_once() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut percent = 0;
        TINY.ensure_local(dir.path(), |file| {
            TINY.copy_verified(&b"abc"[..], file, |p| percent = p)
        })?;
        assert_eq!(percent, 100);
        TINY.ensure_local(dir.path(), |_| panic!("already downloaded"))?;
        assert_eq!(fs::read(dir.path().join(TINY.name))?, b"abc");
        Ok(())
    }

    #[test]
    fn failed_downloads_leave_no_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for data in ["ab", "abcd", "bad"] {
            let result = TINY.ensure_local(dir.path(), |file| {
                TINY.copy_verified(data.as_bytes(), file, |_| {})
            });
            assert!(result.is_err());
            assert_eq!(fs::read_dir(dir.path())?.count(), 0);
        }
        Ok(())
    }

    #[test]
    fn prompt_only_skips_missing_image_models() -> Result<()> {
        let dir = tempfile::tempdir()?;
        fs::write(dir.path().join(QWEN), b"local")?;
        prepare(dir.path(), true, |_, _| panic!("unexpected download"))?;
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        Ok(())
    }
}
